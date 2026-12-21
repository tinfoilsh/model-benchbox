#!/usr/bin/env python3
"""Replay a production-shaped workload against an OpenAI-compatible vLLM endpoint.

Samples (prompt_tokens, generation_tokens) from the cumulative histograms in a
fingerprint file (log-uniform inside each bucket; the two marginals are treated
as independent), builds prompts from Zipf-popular shared-prefix pools sized to
a target prefix-cache hit rate, and issues streaming chat completions with
Poisson arrivals (open loop) or a fixed concurrency (closed loop). Records
TTFT, ITL, TPOT and end-to-end latency per request and prints percentiles next
to the fingerprint's baseline latency when it has one.

Sends TINFOIL_API_KEY as a bearer token when it is set. Point it at a lab
replica only, never at a routed or production endpoint.
"""
import argparse
import asyncio
import contextlib
import json
import math
import os
import random
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

import aiohttp

WORDS = ("the of and to in is that it for on with as was at by an be this from "
         "or which one had not but what all were when there can more if out so "
         "up said about than into them only other time new some could these two "
         "may first then do any like my now over such our man me even most made "
         "after also did many before must through back years where much your way "
         "well down should because each just those people how too little state "
         "good very make world still own see men work long here get both between "
         "life being under never day same another know while last might us great "
         "old year off come since against go came right used take three states "
         "himself few house use during without again place american around "
         "however home small found mrs thought went say part once general high "
         "upon school every don does got united left number course war until "
         "always away something fact though water less public put think almost "
         "hand enough far took head yet government system better set told nothing "
         "night end why called didn eyes find going look asked later knew point "
         "next program city business give group toward young days let room "
         "president side social given present several order national possible "
         "rather second face per among form important often things looked early "
         "white case become large need big four within felt along children saw "
         "best church ever least power development light thing seemed family "
         "interest want members mind country area others turned although open god "
         "service certain kind problem began different door thus help means sense "
         "whole matter perhaps itself times human law line above name example "
         "action company local show whether five history gave today either act "
         "feet across taken quite anything seen having death experience body "
         "half really week word car field already themselves information tell "
         "college together shall money period held keep sure probably real free "
         "seems behind cannot political air question office brought whose "
         "special major heard problems federal became study ago moment available "
         "known result street economic boy position reason change south board "
         "individual job society areas west space turn love community town true "
         "court force full seem age am cost wife future voice wanted came department "
         "center common control necessary policy following front sometimes "
         "girl six women clear further land able run military run million").split()

API_KEY_ENV = "TINFOIL_API_KEY"
DEFAULT_BASE_URL = "http://localhost:8001"
DEFAULT_DURATION_S = 900
DEFAULT_CONCURRENCY = 8
DEFAULT_POOLS = 32
DEFAULT_ZIPF = 1.2
DEFAULT_SEED = 1

# Buckets at or below these sizes mostly hold health checks and probes, not user traffic.
PROBE_MAX_PROMPT_TOKENS = 20
PROBE_MAX_GENERATION_TOKENS = 1
# The +Inf bucket has no upper edge; by default it is sampled up to this multiple of the last finite edge.
INF_BUCKET_EDGE_MULTIPLIER = 2
MIN_PROMPT_TOKENS = 8
# Room left in the context window for the chat template and the instruction added to each prompt.
CONTEXT_MARGIN_TOKENS = 64
# Poisson mode builds a few more requests than rate * duration so arrivals never run out early.
POISSON_REQUEST_HEADROOM = 1.05
POISSON_EXTRA_REQUESTS = 5
POOL_SEED_STRIDE = 1000
UNIQUE_SEED_STRIDE = 7919
WORDS_PER_TOKEN = 0.9
WORD_BATCH_EXTRA = 64
MAX_TOKENIZER_THREADS = 8
SAMPLING_TEMPERATURE = 1.0
ERROR_BODY_CHARS = 300

METRICS_OF_INTEREST = ("vllm:prefix_cache_hits_total", "vllm:prefix_cache_queries_total",
                       "vllm:num_preemptions_total", "vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc",
                       "vllm:num_requests_running", "vllm:num_requests_waiting")


def pct(xs, q):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    f, c = math.floor(k), math.ceil(k)
    if f == c:
        return xs[int(k)]
    return xs[f] + (xs[c] - xs[f]) * (k - f)


def summarize(xs):
    xs = [x for x in xs if x is not None and not math.isnan(x)]
    if not xs:
        return {"n": 0}
    return {"n": len(xs), "mean": statistics.fmean(xs), "p50": pct(xs, .5),
            "p90": pct(xs, .9), "p95": pct(xs, .95), "p99": pct(xs, .99), "max": max(xs)}


class BucketSampler:
    """Sample from a cumulative log-bucket histogram, log-uniform within a bucket."""

    def __init__(self, cumulative, rng, lo_cut=None, inf_cap=None):
        items = sorted((float("inf") if k == "+Inf" else float(k), float(v)) for k, v in cumulative.items())
        finite = [edge for edge, _ in items if edge != float("inf")]
        if inf_cap is None:
            inf_cap = (finite[-1] if finite else 1.0) * INF_BUCKET_EDGE_MULTIPLIER
        self.rng = rng
        edges, counts, prev_cum, prev_edge = [], [], 0.0, 0.0
        for edge, cum in items:
            cnt = cum - prev_cum
            hi = edge if edge != float("inf") else float(inf_cap)
            if cnt > 0 and (lo_cut is None or hi > lo_cut):
                edges.append((max(prev_edge, lo_cut or 0.0), hi))
                counts.append(cnt)
            prev_cum, prev_edge = cum, edge
        if not edges:
            raise ValueError("histogram has no samples above the probe cutoff")
        self.edges, self.weights = edges, counts
        self.max_value = max(hi for _, hi in edges)

    def sample(self):
        lo, hi = self.rng.choices(self.edges, weights=self.weights)[0]
        lo = max(lo, 1.0)
        return int(round(math.exp(self.rng.uniform(math.log(lo), math.log(hi)))))


class Corpus:
    """Deterministic token sequences per shared-prefix pool + unique filler."""

    def __init__(self, tokenizer, pools, max_tokens, seed):
        self.tok = tokenizer
        self.pool_ids = []
        for p in range(pools):
            rng = random.Random(seed * POOL_SEED_STRIDE + p)
            self.pool_ids.append(self._ids(rng, max_tokens))
        self.seed = seed

    def _ids(self, rng, n):
        ids = []
        while len(ids) < n:
            text = " ".join(rng.choice(WORDS) for _ in range(int(n * WORDS_PER_TOKEN) + WORD_BATCH_EXTRA))
            ids.extend(self.tok.encode(text, add_special_tokens=False))
        return ids[:n]

    def prefix(self, pool, n):
        return self.tok.decode(self.pool_ids[pool][:n]) if n > 0 else ""

    def unique(self, req_id, n, seed=None):
        rng = random.Random((self.seed if seed is None else seed) * UNIQUE_SEED_STRIDE + req_id)
        return self.tok.decode(self._ids(rng, n)) if n > 0 else ""


def build_requests(fp, args, tokenizer):
    rng = random.Random(args.seed)
    prompt_s = BucketSampler(fp["prompt_bucket_cumulative"], rng,
                             lo_cut=PROBE_MAX_PROMPT_TOKENS if args.exclude_probes else None,
                             inf_cap=args.prompt_tail_cap)
    gen_s = BucketSampler(fp["generation_bucket_cumulative"], rng,
                          lo_cut=PROBE_MAX_GENERATION_TOKENS if args.exclude_probes else None,
                          inf_cap=args.gen_tail_cap)
    n = args.num_requests
    if n is None:
        n = int(args.rate * args.duration * POISSON_REQUEST_HEADROOM) + POISSON_EXTRA_REQUESTS
    max_gen = args.max_model_len - MIN_PROMPT_TOKENS - CONTEXT_MARGIN_TOKENS
    pool_tokens = min(int(prompt_s.max_value), args.max_model_len)
    corpus = Corpus(tokenizer, args.pools, pool_tokens, args.pool_seed if args.pool_seed is not None else args.seed)
    zipf_w = [1.0 / ((i + 1) ** args.zipf) for i in range(args.pools)]
    reqs = []
    for i in range(n):
        p, g = prompt_s.sample(), gen_s.sample()
        g = min(g, max_gen)
        p = min(p, args.max_model_len - g - CONTEXT_MARGIN_TOKENS)
        p = max(p, MIN_PROMPT_TOKENS)
        pool = rng.choices(range(args.pools), weights=zipf_w)[0]
        pre = int(round(args.hit_rate * p)) if args.hit_rate > 0 else 0
        reqs.append({"id": i, "prompt_tokens_target": p, "gen_tokens": g, "pool": pool, "prefix_tokens": pre})

    # Materialize text in a thread pool (tokenizer decode is CPU-bound).
    def mat(r):
        sys_txt = corpus.prefix(r["pool"], r["prefix_tokens"])
        usr_txt = corpus.unique(r["id"], r["prompt_tokens_target"] - r["prefix_tokens"], seed=args.seed)
        msgs = []
        if sys_txt:
            msgs.append({"role": "system", "content": "Reference material:\n" + sys_txt})
        msgs.append({"role": "user", "content": usr_txt + "\n\nContinue this text."})
        r["messages"] = msgs
        return r
    with ThreadPoolExecutor(max_workers=min(MAX_TOKENIZER_THREADS, os.cpu_count() or 4)) as ex:
        reqs = list(ex.map(mat, reqs))
    # Arrival schedule
    t = 0.0
    for r in reqs:
        if args.mode == "poisson":
            t += rng.expovariate(args.rate)
        r["t_offset"] = t
    return reqs


async def fetch_metrics(session, base):
    try:
        async with session.get(base + "/metrics") as resp:
            txt = await resp.text()
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}
    out = {}
    for line in txt.splitlines():
        if line.startswith("#"):
            continue
        for w in METRICS_OF_INTEREST:
            if line.startswith(w):
                try:
                    out[w] = out.get(w, 0.0) + float(line.rsplit(" ", 1)[1])
                except ValueError:
                    pass
    return out


async def one_request(session, base, model, r, limiter, results, extra, verbose):
    body = {
        "model": model,
        "messages": r["messages"],
        "max_tokens": r["gen_tokens"],
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": SAMPLING_TEMPERATURE,
    }
    body.update(extra)
    rec = {k: r[k] for k in ("id", "prompt_tokens_target", "gen_tokens", "pool", "prefix_tokens", "t_offset")}
    async with limiter:
        t0 = time.perf_counter()
        rec["t_start"] = t0
        first, last, n_chunks, itls, usage, err, finish = None, None, 0, [], None, None, None
        try:
            async with session.post(base + "/v1/chat/completions", json=body) as resp:
                rec["status"] = resp.status
                if resp.status != 200:
                    err = (await resp.text())[:ERROR_BODY_CHARS]
                else:
                    async for raw in resp.content:
                        line = raw.decode("utf-8", "replace").strip()
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        try:
                            obj = json.loads(data)
                        except json.JSONDecodeError:
                            continue
                        now = time.perf_counter()
                        if obj.get("usage"):
                            usage = obj["usage"]
                        ch = obj.get("choices") or []
                        if ch:
                            d = ch[0].get("delta") or {}
                            if d.get("content") or d.get("reasoning") or d.get("reasoning_content") or d.get("tool_calls"):
                                if first is None:
                                    first = now
                                elif last is not None:
                                    itls.append(now - last)
                                last = now
                                n_chunks += 1
                            if ch[0].get("finish_reason"):
                                finish = ch[0]["finish_reason"]
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"[:ERROR_BODY_CHARS]
        t1 = time.perf_counter()
    rec.update({
        "ttft": (first - t0) if first else None,
        "e2e": t1 - t0,
        "itl_p50": pct(itls, .5) if itls else None,
        "itl_p95": pct(itls, .95) if itls else None,
        "itl_p99": pct(itls, .99) if itls else None,
        "itl_mean": statistics.fmean(itls) if itls else None,
        "chunks": n_chunks,
        "finish_reason": finish,
        "error": err,
    })
    if usage:
        rec["prompt_tokens"] = usage.get("prompt_tokens")
        rec["completion_tokens"] = usage.get("completion_tokens")
        ptd = usage.get("prompt_tokens_details") or {}
        rec["cached_tokens"] = ptd.get("cached_tokens")
        ct = rec["completion_tokens"] or 0
        if first and ct > 1:
            rec["tpot"] = (t1 - first) / (ct - 1)
    results.append(rec)
    if verbose:
        print(f"  req {rec['id']:4d} status={rec.get('status')} in={rec.get('prompt_tokens')} "
              f"cached={rec.get('cached_tokens')} out={rec.get('completion_tokens')} "
              f"ttft={rec['ttft'] and round(rec['ttft'], 3)} e2e={round(rec['e2e'], 1)} "
              f"itl50={rec['itl_p50'] and round(rec['itl_p50'] * 1000, 1)}ms {rec['error'] or ''}", flush=True)
    # itls kept out of the record to keep files small; percentiles retained
    return rec


async def run(args, reqs, extra):
    timeout = aiohttp.ClientTimeout(total=None, sock_read=None)
    conn = aiohttp.TCPConnector(limit=0)
    key = os.environ.get(API_KEY_ENV, "").strip()
    headers = {"Authorization": "Bearer " + key} if key else {}
    async with aiohttp.ClientSession(timeout=timeout, connector=conn, headers=headers) as session:
        m0 = await fetch_metrics(session, args.base_url)
        results = []
        if args.mode == "concurrency":
            limiter = asyncio.Semaphore(args.concurrency)
        else:
            limiter = contextlib.nullcontext()
        t_start = time.perf_counter()
        tasks = []
        for r in reqs:
            if args.mode == "poisson":
                delay = r["t_offset"] - (time.perf_counter() - t_start)
                if delay > 0:
                    await asyncio.sleep(delay)
                if args.duration and (time.perf_counter() - t_start) > args.duration:
                    break
            tasks.append(asyncio.create_task(
                one_request(session, args.base_url, args.model, r, limiter, results, extra, args.verbose)))
        await asyncio.gather(*tasks)
        wall = time.perf_counter() - t_start
        m1 = await fetch_metrics(session, args.base_url)
    return results, wall, m0, m1


def report(args, fp, results, wall, m0, m1):
    ok = [r for r in results if r.get("status") == 200 and not r.get("error")]
    ttft = summarize([r["ttft"] for r in ok])
    itl_all = summarize([r["itl_p50"] for r in ok])  # per-request medians
    itl95 = summarize([r["itl_p95"] for r in ok])
    tpot = summarize([r.get("tpot") for r in ok])
    e2e = summarize([r["e2e"] for r in ok])
    in_tok = sum(r.get("prompt_tokens") or 0 for r in ok)
    out_tok = sum(r.get("completion_tokens") or 0 for r in ok)
    cached = sum(r.get("cached_tokens") or 0 for r in ok)
    hits = queries = None
    if "vllm:prefix_cache_hits_total" in m0 and "vllm:prefix_cache_hits_total" in m1:
        hits = m1["vllm:prefix_cache_hits_total"] - m0["vllm:prefix_cache_hits_total"]
        queries = m1.get("vllm:prefix_cache_queries_total", 0) - m0.get("vllm:prefix_cache_queries_total", 0)
    baseline = fp.get("baseline_latency") or {}
    summary = {
        "mode": args.mode, "rate": args.rate, "concurrency": args.concurrency, "hit_rate_target": args.hit_rate,
        "requests": len(results), "ok": len(ok), "errors": len(results) - len(ok), "wall_s": wall,
        "achieved_rps": len(ok) / wall if wall else None,
        "input_tokens": in_tok, "output_tokens": out_tok, "cached_tokens_billing": cached,
        "cached_fraction_billing": (cached / in_tok) if in_tok else None,
        "engine_prefix_hit_rate": (hits / queries) if queries else None,
        "output_tok_per_s": out_tok / wall if wall else None,
        "ttft": ttft, "itl_req_p50": itl_all, "itl_req_p95": itl95, "tpot": tpot, "e2e": e2e,
        "preemptions": (m1.get("vllm:num_preemptions_total", 0) - m0.get("vllm:num_preemptions_total", 0)),
        "finish_reasons": {k: sum(1 for r in ok if r.get("finish_reason") == k) for k in set(r.get("finish_reason") for r in ok)},
        "baseline_latency": baseline,
    }
    load = f"rate={args.rate}" if args.mode == "poisson" else f"conc={args.concurrency}"
    print("\n=== replay summary ===")
    print(f"mode={args.mode} {load} hit_rate_target={args.hit_rate} "
          f"requests={len(results)} ok={len(ok)} errors={len(results) - len(ok)} wall={wall:.0f}s "
          f"achieved_rps={summary['achieved_rps']:.3f}")
    fp_hit = f" (fingerprint {fp['prefix_cache_hit_rate']})" if "prefix_cache_hit_rate" in fp else ""
    print(f"tokens in={in_tok} out={out_tok} cached(billing)={cached} "
          f"cached_frac={summary['cached_fraction_billing'] and round(summary['cached_fraction_billing'], 3)} "
          f"engine_prefix_hit={summary['engine_prefix_hit_rate'] and round(summary['engine_prefix_hit_rate'], 3)}"
          f"{fp_hit} preemptions={summary['preemptions']}")

    def row(name, s, base_row=None, scale=1.0, unit="s"):
        if s.get("n", 0) == 0:
            print(f"{name:<10} n=0")
            return
        line = f"{name:<10} mean={s['mean'] * scale:8.3f} p50={s['p50'] * scale:8.3f} p95={s['p95'] * scale:8.3f} p99={s['p99'] * scale:8.3f} {unit}"
        if base_row:
            nan = float("nan")
            line += (f"   | baseline p50={base_row.get('p50', nan) * scale:.3f} "
                     f"p95={base_row.get('p95', nan) * scale:.3f} p99={base_row.get('p99', nan) * scale:.3f}")
        print(line)
    row("TTFT", ttft, baseline.get("ttft"))
    row("ITL(p50/r)", itl_all, baseline.get("itl"), 1000, "ms")
    row("ITL(p95/r)", itl95, None, 1000, "ms")
    row("TPOT", tpot, None, 1000, "ms")
    row("e2e", e2e, baseline.get("e2e"))
    slo = fp.get("slo") or {}
    slo_checks = []
    if "ttft_p95_s" in slo:
        v = ttft.get("p95", float("nan"))
        slo_checks.append(f"TTFT p95 {v:.2f}s vs {slo['ttft_p95_s']}s -> {'PASS' if v <= slo['ttft_p95_s'] else 'FAIL'}")
    if "itl_p95_s" in slo:
        v = itl_all.get("p95", float("nan"))
        slo_checks.append(f"ITL p95(of per-req p50) {v * 1000:.1f}ms vs {slo['itl_p95_s'] * 1000:.0f}ms -> "
                          f"{'PASS' if v <= slo['itl_p95_s'] else 'FAIL'}")
    if slo_checks:
        print("SLO check: " + "; ".join(slo_checks))
    return summary


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fingerprint", required=True, help="workload fingerprint JSON (format in README.md)")
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL,
                    help="endpoint root without /v1 (default: %(default)s, the local engine from bench/serve.sh)")
    ap.add_argument("--model", required=True, help="served model name")
    ap.add_argument("--tokenizer", required=True, help="model directory or Hugging Face repo ID")
    ap.add_argument("--trust-remote-code", action="store_true", help="allow custom tokenizer code")
    ap.add_argument("--max-model-len", type=int, required=True,
                    help="context length of the endpoint; prompts and outputs are clamped to fit")
    ap.add_argument("--mode", choices=["poisson", "concurrency"], default="poisson")
    ap.add_argument("--rate", type=float, default=None,
                    help="Poisson arrival rate in requests/s (default: the fingerprint's arrival.mean_rps)")
    ap.add_argument("--duration", type=float, default=DEFAULT_DURATION_S,
                    help="seconds of arrivals in poisson mode (default: %(default)s)")
    ap.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY,
                    help="requests in flight in concurrency mode (default: %(default)s)")
    ap.add_argument("--num-requests", type=int, default=None,
                    help="requests to send; required in concurrency mode (default in poisson mode: rate * duration)")
    ap.add_argument("--hit-rate", type=float, default=None,
                    help="shared-prefix fraction of each prompt, 0 for cold prompts "
                         "(default: the fingerprint's prefix_cache_hit_rate, else 0)")
    ap.add_argument("--pools", type=int, default=DEFAULT_POOLS,
                    help="number of shared-prefix pools (default: %(default)s)")
    ap.add_argument("--zipf", type=float, default=DEFAULT_ZIPF,
                    help="Zipf exponent for pool popularity (default: %(default)s)")
    ap.add_argument("--exclude-probes", action="store_true", default=True,
                    help="skip the smallest buckets, which mostly hold health checks (default)")
    ap.add_argument("--include-probes", dest="exclude_probes", action="store_false")
    ap.add_argument("--prompt-tail-cap", type=int, default=None,
                    help="upper edge for the prompt +Inf bucket (default: twice the last finite edge)")
    ap.add_argument("--gen-tail-cap", type=int, default=None,
                    help="upper edge for the generation +Inf bucket (default: twice the last finite edge)")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED,
                    help="request sampling and unique-text seed (default: %(default)s)")
    ap.add_argument("--pool-seed", type=int, default=None,
                    help="shared-prefix pool seed (default: --seed). Keep it FIXED across runs and vary --seed so "
                         "pools stay warm but no full prompt repeats; identical seeds across runs make every "
                         "prompt a 100%% cache hit")
    ap.add_argument("--extra-body", default="{}", help="JSON merged into every request body")
    ap.add_argument("--out", default=None, help="results prefix (writes .jsonl + .summary.json)")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="build requests and print shape stats only")
    args = ap.parse_args()
    if args.mode == "concurrency" and args.num_requests is None:
        ap.error("--num-requests is required in concurrency mode")
    if args.num_requests is not None and args.num_requests < 1:
        ap.error("--num-requests must be at least 1")
    if args.max_model_len <= MIN_PROMPT_TOKENS + CONTEXT_MARGIN_TOKENS:
        ap.error(f"--max-model-len must be larger than {MIN_PROMPT_TOKENS + CONTEXT_MARGIN_TOKENS}")
    try:
        args.extra = json.loads(args.extra_body)
    except ValueError as e:
        ap.error(f"--extra-body is not valid JSON: {e}")
    with open(args.fingerprint) as f:
        fp = json.load(f)
    for key in ("prompt_bucket_cumulative", "generation_bucket_cumulative"):
        if key not in fp:
            ap.error(f"fingerprint has no {key}")
    if args.rate is None:
        args.rate = (fp.get("arrival") or {}).get("mean_rps")
    if args.mode == "poisson" and not args.rate:
        ap.error("poisson mode needs --rate or arrival.mean_rps in the fingerprint")
    if args.hit_rate is None:
        args.hit_rate = fp.get("prefix_cache_hit_rate", 0.0)
    return args, fp


def main():
    args, fp = parse_args()
    from transformers import AutoTokenizer  # noqa: WPS433
    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=args.trust_remote_code)
    t0 = time.time()
    reqs = build_requests(fp, args, tok)
    ps = [r["prompt_tokens_target"] for r in reqs]
    gs = [r["gen_tokens"] for r in reqs]
    print(f"built {len(reqs)} requests in {time.time() - t0:.0f}s; prompt p50={pct(ps, .5):.0f} p90={pct(ps, .9):.0f} "
          f"p95={pct(ps, .95):.0f} mean={statistics.fmean(ps):.0f}; gen p50={pct(gs, .5):.0f} p90={pct(gs, .9):.0f} "
          f"p95={pct(gs, .95):.0f} p99={pct(gs, .99):.0f} mean={statistics.fmean(gs):.0f}; "
          f"last arrival at t={reqs[-1]['t_offset']:.0f}s", flush=True)
    if args.dry_run:
        return
    results, wall, m0, m1 = asyncio.run(run(args, reqs, args.extra))
    summary = report(args, fp, results, wall, m0, m1)
    if args.out:
        with open(args.out + ".jsonl", "w") as f:
            for r in sorted(results, key=lambda x: x["id"]):
                f.write(json.dumps(r) + "\n")
        with open(args.out + ".summary.json", "w") as f:
            json.dump({"args": vars(args), "summary": summary, "metrics_before": m0, "metrics_after": m1}, f, indent=1)
        print(f"wrote {args.out}.jsonl / .summary.json")


if __name__ == "__main__":
    main()
