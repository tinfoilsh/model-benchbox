#!/usr/bin/env python3
"""Correctness battery for a candidate model behind an OpenAI-compatible vLLM endpoint.

Checks health and model listing, chat (non-streaming and streaming), usage
accounting, reasoning effort levels, the thinking-off toggle, tool calling
(auto and strict), structured output (json_schema and json_object), CJK
output integrity, long generation, cached-token accounting, greedy
determinism, and needle-in-a-haystack retrieval at long context.

Prints PASS, FAIL, or WARN per check and exits 1 if any check fails. Sends
TINFOIL_API_KEY as a bearer token when it is set.
"""
import argparse
import json
import os
import random
import sys
import time

import requests

API_KEY_ENV = "TINFOIL_API_KEY"
DEFAULT_BASE_URL = "http://localhost:8001"
DEFAULT_REASONING_EFFORTS = "low,high"
DEFAULT_THINKING_OFF_KWARGS = '{"enable_thinking": false}'
DEFAULT_JSON_REPEATS = 4
DEFAULT_JSON_MAX_TOKENS = 3000
DEFAULT_LONG_GEN_TOKENS = 3000

METADATA_TIMEOUT_S = 30
STREAM_TIMEOUT_S = 600
REQUEST_TIMEOUT_S = 1800
LONG_REQUEST_TIMEOUT_S = 3600

# Output budgets per check, sized so reasoning models can finish thinking.
CHAT_MAX_TOKENS = 600
STREAM_MAX_TOKENS = 400
EFFORT_MAX_TOKENS = 4000
THINKING_OFF_MAX_TOKENS = 300
TOOL_MAX_TOKENS = 2000
STRICT_TOOL_MAX_TOKENS = 3000
JSON_OBJECT_MAX_TOKENS = 1500
CJK_MAX_TOKENS = 2500
CACHE_MAX_TOKENS = 50
DETERMINISM_MAX_TOKENS = 800
NEEDLE_MAX_TOKENS = 400

JSON_TEMPERATURE = 1.0
CJK_TEMPERATURE = 0.7
GREEDY_SEED = 7
NEEDLE_SEED = 1
NEEDLE_CODE_MIN = 100000
NEEDLE_CODE_MAX = 999999
# Filler words to generate per target token before trimming to the exact length.
NEEDLE_WORDS_PER_TOKEN = 0.8
# Tokens left free after the filler for the question and the chat template.
NEEDLE_QUESTION_RESERVE_TOKENS = 64
NEEDLE_FILLER_WORDS = ("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi "
                       "omicron pi rho sigma tau upsilon").split()
CACHE_PROMPT_FACTS = 3000
# Forced generations may stop a few tokens short when the stream ends on a multi-token boundary.
LONG_GEN_TOLERANCE_TOKENS = 8

DETAIL_PRINT_CHARS = 400
ERROR_BODY_CHARS = 200
CONTENT_PREVIEW_CHARS = 80
REPLACEMENT_CHAR = "\ufffd"
THINK_TAGS = ("<think>", "</think>")

COMPANY_KEYS = {"name", "founded", "tags"}
MIN_TAGS = 2
MAX_TAGS = 4
COMPANY_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "founded": {"type": "integer"},
        "tags": {"type": "array", "items": {"type": "string"}, "minItems": MIN_TAGS, "maxItems": MAX_TAGS},
    },
    "required": sorted(COMPANY_KEYS),
    "additionalProperties": False,
}

WEATHER_TOOL = {"type": "function", "function": {
    "name": "get_weather", "description": "Get current weather for a city",
    "parameters": {"type": "object",
                   "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}},
                   "required": ["city"]}}}

FLIGHT_KEYS = {"origin", "destination", "passengers"}
FLIGHT_TOOL = {"type": "function", "function": {
    "name": "book_flight", "strict": True, "description": "Book a flight",
    "parameters": {"type": "object", "additionalProperties": False,
                   "properties": {"origin": {"type": "string"}, "destination": {"type": "string"},
                                  "passengers": {"type": "integer"}},
                   "required": sorted(FLIGHT_KEYS)}}}

CJK_PROMPTS = (("ko", "한국의 역사에 대해 다섯 문장으로 설명해 주세요."),
               ("zh", "请用五句话介绍一下长江。"),
               ("ja", "富士山について五つの文で説明してください。"))


class Battery:
    def __init__(self, base_url, model):
        self.base = base_url.rstrip("/")
        self.model = model
        self.session = requests.Session()
        key = os.environ.get(API_KEY_ENV, "").strip()
        if key:
            self.session.headers["Authorization"] = "Bearer " + key
        self.results = []

    def record(self, name, ok, detail="", warn=False):
        status = "PASS" if ok else ("WARN" if warn else "FAIL")
        self.results.append({"check": name, "status": status, "detail": detail})
        print(f"{status:4} {name}: {detail}"[:DETAIL_PRINT_CHARS], flush=True)

    def get(self, path):
        return self.session.get(self.base + path, timeout=METADATA_TIMEOUT_S)

    def chat(self, messages, timeout=REQUEST_TIMEOUT_S, **fields):
        body = {"model": self.model, "messages": messages, **fields}
        t0 = time.perf_counter()
        r = self.session.post(self.base + "/v1/chat/completions", json=body, timeout=timeout)
        return r, time.perf_counter() - t0


def msg_fields(r):
    j = r.json()
    m = j["choices"][0]["message"]
    return j, m, (m.get("reasoning") or m.get("reasoning_content") or ""), (m.get("content") or "")


def http_detail(r):
    return f"HTTP {r.status_code} {r.text[:ERROR_BODY_CHARS]}"


def user(content):
    return [{"role": "user", "content": content}]


def effort_field(effort):
    return {"reasoning_effort": effort} if effort else {}


def effort_label(effort):
    return f" (reasoning_effort={effort})" if effort else ""


def stress_efforts(a):
    """Highest then lowest configured effort, or no effort field at all."""
    if not a.efforts:
        return [None]
    return list(dict.fromkeys([a.efforts[-1], a.efforts[0]]))


def valid_company(content):
    try:
        o = json.loads(content)
    except ValueError:
        return False
    return (isinstance(o, dict) and set(o) == COMPANY_KEYS and isinstance(o["founded"], int)
            and isinstance(o["tags"], list) and MIN_TAGS <= len(o["tags"]) <= MAX_TAGS)


def check_health(b, a):
    r = b.get("/health")
    b.record("health", r.status_code == 200, f"HTTP {r.status_code}")


def check_models(b, a):
    r = b.get("/v1/models")
    if r.status_code != 200:
        b.record("models lists served name", False, http_detail(r))
        return
    ids = [m["id"] for m in r.json().get("data", [])]
    b.record("models lists served name", a.model in ids, str(ids))


def check_chat(b, a):
    r, dt = b.chat(user("In one sentence, what is confidential computing?"), max_tokens=CHAT_MAX_TOKENS)
    if r.status_code != 200:
        b.record("chat non-stream", False, http_detail(r))
        return
    j, _, reasoning, content = msg_fields(r)
    b.record("chat non-stream", bool(content.strip()) and THINK_TAGS[1] not in content,
             f"{dt:.2f}s finish={j['choices'][0]['finish_reason']} reasoning_len={len(reasoning)} "
             f"content={content[:CONTENT_PREVIEW_CHARS]!r}")
    u = j.get("usage", {})
    b.record("usage present", bool(u.get("prompt_tokens")) and bool(u.get("completion_tokens")), json.dumps(u))


def check_stream(b, a):
    body = {"model": a.model, "messages": user("Count from 1 to 15, comma separated."),
            "max_tokens": STREAM_MAX_TOKENS, "stream": True, "stream_options": {"include_usage": True}}
    t0 = time.perf_counter()
    first = None
    n_reason = n_content = 0
    usage = None
    with b.session.post(b.base + "/v1/chat/completions", json=body, stream=True, timeout=STREAM_TIMEOUT_S) as resp:
        if resp.status_code != 200:
            b.record("chat stream", False, http_detail(resp))
            return
        for line in resp.iter_lines():
            if not line or not line.startswith(b"data:"):
                continue
            d = line[5:].strip()
            if d == b"[DONE]":
                break
            o = json.loads(d)
            if o.get("usage"):
                usage = o["usage"]
            ch = o.get("choices") or []
            if ch:
                delta = ch[0].get("delta") or {}
                has_reasoning = bool(delta.get("reasoning") or delta.get("reasoning_content"))
                n_reason += has_reasoning
                n_content += bool(delta.get("content"))
                if first is None and (delta.get("content") or has_reasoning):
                    first = time.perf_counter() - t0
    b.record("chat stream", n_content > 0 and usage is not None,
             f"ttft={first and round(first, 3)}s reasoning_chunks={n_reason} content_chunks={n_content} usage={usage}")


def check_reasoning_efforts(b, a):
    if not a.efforts:
        return
    lens = {}
    for eff in a.efforts:
        r, _ = b.chat(user("Is 221 prime? Answer yes or no with a short justification."),
                      max_tokens=EFFORT_MAX_TOKENS, reasoning_effort=eff, temperature=0)
        if r.status_code == 200:
            j, _, reasoning, _ = msg_fields(r)
            lens[eff] = (j["usage"]["completion_tokens"], len(reasoning))
        else:
            lens[eff] = (f"HTTP {r.status_code}", r.text[:ERROR_BODY_CHARS])
    ok = all(isinstance(v[0], int) for v in lens.values())
    b.record(f"reasoning_effort {'/'.join(a.efforts)} accepted", ok, str(lens))
    lo, hi = a.efforts[0], a.efforts[-1]
    if ok and lo != hi:
        b.record(f"reasoning_effort {lo} <= {hi} (completion tokens)", lens[lo][0] <= lens[hi][0], str(lens),
                 warn=True)


def check_thinking_off(b, a):
    if a.thinking_off_kwargs is None:
        return
    # A chat template that ignores the toggle while the reasoning parser honors it
    # sends the reasoning into content (vLLM issue #54744).
    r, _ = b.chat(user("What is 2+2? Answer with just the number."), max_tokens=THINKING_OFF_MAX_TOKENS,
                  chat_template_kwargs=a.thinking_off_kwargs, temperature=0)
    if r.status_code != 200:
        b.record("thinking-off request accepted", False, http_detail(r))
        return
    _, _, reasoning, content = msg_fields(r)
    leaked = any(tag in content for tag in THINK_TAGS)
    b.record(f"thinking off {json.dumps(a.thinking_off_kwargs)} does not leak reasoning into content", not leaked,
             f"content={content[:CONTENT_PREVIEW_CHARS]!r} reasoning_len={len(reasoning)}", warn=True)


def check_tool_auto(b, a):
    r, _ = b.chat(user("What's the weather in Paris in celsius? Use the tool."), max_tokens=TOOL_MAX_TOKENS,
                  tools=[WEATHER_TOOL], tool_choice="auto")
    ok = False
    detail = http_detail(r)
    if r.status_code == 200:
        j, m, _, _ = msg_fields(r)
        tcs = m.get("tool_calls") or []
        detail = f"finish={j['choices'][0]['finish_reason']} tool_calls={json.dumps(tcs)[:ERROR_BODY_CHARS]}"
        try:
            ok = (bool(tcs) and tcs[0]["function"]["name"] == "get_weather"
                  and "city" in json.loads(tcs[0]["function"]["arguments"]))
        except Exception as e:  # noqa: BLE001
            detail += f" parse-error {e}"
    b.record("tool call auto parsed", ok, detail)


def check_tool_strict(b, a):
    for eff in stress_efforts(a):
        r, dt = b.chat(user("Book a flight from SFO to JFK for 2 passengers."), max_tokens=STRICT_TOOL_MAX_TOKENS,
                       tools=[FLIGHT_TOOL], tool_choice="required", **effort_field(eff))
        ok, detail = False, http_detail(r)
        if r.status_code == 200:
            _, m, _, _ = msg_fields(r)
            tcs = m.get("tool_calls") or []
            detail = f"{dt:.1f}s tool_calls={json.dumps(tcs)[:ERROR_BODY_CHARS]}"
            try:
                args_ = json.loads(tcs[0]["function"]["arguments"])
                ok = set(args_) == FLIGHT_KEYS and isinstance(args_["passengers"], int)
            except Exception as e:  # noqa: BLE001
                detail += f" parse-error {e}"
        b.record(f"strict:true tool{effort_label(eff)}", ok, detail)


def check_json_schema(b, a):
    # Sampled and repeated because structured output combined with speculative
    # decoding has failed intermittently upstream (vLLM issues #46118 and #49694).
    response_format = {"type": "json_schema",
                       "json_schema": {"name": "company", "schema": COMPANY_SCHEMA, "strict": True}}
    for eff in stress_efforts(a):
        good, runaways, fails = 0, 0, []
        for i in range(a.json_repeats):
            r, _ = b.chat(user(f"Describe a fictional company #{i} as JSON."), max_tokens=a.json_max_tokens,
                          temperature=JSON_TEMPERATURE, response_format=response_format, **effort_field(eff))
            if r.status_code != 200:
                fails.append(http_detail(r))
                continue
            j, _, _, content = msg_fields(r)
            if valid_company(content):
                good += 1
                continue
            finish = j["choices"][0]["finish_reason"]
            runaways += finish == "length"
            reasoning_tokens = ((j.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens")
            fails.append(f"finish={finish} reasoning_tokens={reasoning_tokens} "
                         f"head={content[:CONTENT_PREVIEW_CHARS]!r} tail={content[-CONTENT_PREVIEW_CHARS:]!r}")
        b.record(f"json_schema strict x{a.json_repeats}{effort_label(eff)}", good == a.json_repeats,
                 f"{good}/{a.json_repeats} valid, {runaways} hit max_tokens={a.json_max_tokens}; fails={fails}")


def check_json_object(b, a):
    r, _ = b.chat(user("Return a JSON object with keys a and b holding small integers."),
                  max_tokens=JSON_OBJECT_MAX_TOKENS, response_format={"type": "json_object"})
    ok = False
    detail = http_detail(r)
    if r.status_code == 200:
        _, _, _, content = msg_fields(r)
        try:
            ok = isinstance(json.loads(content), dict)
        except ValueError:
            pass
        detail = f"content={content[:CONTENT_PREVIEW_CHARS]!r}"
    b.record("json_object", ok, detail)


def check_cjk(b, a):
    # U+FFFD in decoded output means the model emitted invalid UTF-8 byte tokens,
    # seen with some quantized checkpoints (vLLM issue #54150).
    bad = []
    for lang, prompt in CJK_PROMPTS:
        r, _ = b.chat(user(prompt), max_tokens=CJK_MAX_TOKENS, temperature=CJK_TEMPERATURE,
                      **effort_field(a.low_effort))
        if r.status_code != 200:
            bad.append(f"{lang}: HTTP {r.status_code}")
            continue
        _, _, reasoning, content = msg_fields(r)
        n_bad = content.count(REPLACEMENT_CHAR) + reasoning.count(REPLACEMENT_CHAR)
        if n_bad or not content.strip():
            bad.append(f"{lang}: U+FFFD={n_bad} content={content[:CONTENT_PREVIEW_CHARS]!r}")
    b.record("CJK output has no U+FFFD", not bad, "; ".join(bad) or "/".join(lang for lang, _ in CJK_PROMPTS) + " clean")


def check_long_generation(b, a):
    if a.long_gen <= 0:
        return
    r, dt = b.chat(user("Write a very long story."), max_tokens=a.long_gen, ignore_eos=True,
                   timeout=LONG_REQUEST_TIMEOUT_S)
    ok = r.status_code == 200
    detail = http_detail(r)
    if ok:
        j = r.json()
        ct = j["usage"]["completion_tokens"]
        detail = f"{dt:.1f}s completion_tokens={ct} ({ct / dt:.1f} tok/s) finish={j['choices'][0]['finish_reason']}"
        ok = ct >= a.long_gen - LONG_GEN_TOLERANCE_TOKENS
    b.record(f"long generation {a.long_gen} tokens", ok, detail)


def check_cached_tokens(b, a):
    prompt = ("Background: " + " ".join(f"fact{i}" for i in range(CACHE_PROMPT_FACTS))
              + "\nSummarize the background in one line.")
    b.chat(user(prompt), max_tokens=CACHE_MAX_TOKENS, **effort_field(a.low_effort))
    r, _ = b.chat(user(prompt), max_tokens=CACHE_MAX_TOKENS, **effort_field(a.low_effort))
    if r.status_code != 200:
        b.record("prompt_tokens_details.cached_tokens on repeat", False, http_detail(r))
        return
    u = r.json().get("usage", {})
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
    detail = f"prompt_tokens={u.get('prompt_tokens')} cached_tokens={cached}"
    if cached is None:
        detail += " (the server reports cached tokens only with --enable-prompt-tokens-details)"
    b.record("prompt_tokens_details.cached_tokens on repeat", cached is not None and cached > 0, detail)


def check_determinism(b, a):
    outs = []
    for _ in range(2):
        r, _ = b.chat(user("List three prime numbers greater than 100."), max_tokens=DETERMINISM_MAX_TOKENS,
                      temperature=0, seed=GREEDY_SEED, **effort_field(a.low_effort))
        outs.append(msg_fields(r)[3] if r.status_code == 200 else None)
    ok = None not in outs and outs[0] == outs[1]
    preview = [o[:CONTENT_PREVIEW_CHARS] if o is not None else "request failed" for o in outs]
    b.record("greedy determinism (2 identical runs)", ok, f"{preview[0]!r} vs {preview[1]!r}", warn=True)


def check_needle(b, a):
    if not a.needle_contexts:
        return
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer, trust_remote_code=a.trust_remote_code)
    rng = random.Random(NEEDLE_SEED)
    for length in a.needle_contexts:
        code = str(rng.randint(NEEDLE_CODE_MIN, NEEDLE_CODE_MAX))
        needle = f"The secret launch code is {code}."
        n_words = int(length * NEEDLE_WORDS_PER_TOKEN)
        filler_ids = tok.encode(" ".join(rng.choice(NEEDLE_FILLER_WORDS) for _ in range(n_words)),
                                add_special_tokens=False)
        while len(filler_ids) < length:
            filler_ids += filler_ids[: length - len(filler_ids)]
        half = length // 2
        text = (tok.decode(filler_ids[:half]) + "\n" + needle + "\n"
                + tok.decode(filler_ids[half:length - NEEDLE_QUESTION_RESERVE_TOKENS]))
        r, dt = b.chat(user(text + "\n\nWhat is the secret launch code? Reply with the number only."),
                       max_tokens=NEEDLE_MAX_TOKENS, temperature=0, timeout=LONG_REQUEST_TIMEOUT_S,
                       **effort_field(a.low_effort))
        if r.status_code != 200:
            b.record(f"needle @ {length} tokens", False, f"{dt:.1f}s {http_detail(r)}")
            continue
        j, _, _, content = msg_fields(r)
        b.record(f"needle @ {length} tokens", code in content,
                 f"{dt:.1f}s prompt_tokens={j['usage']['prompt_tokens']} answer={content[:40]!r}")


CHECKS = (check_health, check_models, check_chat, check_stream, check_reasoning_efforts, check_thinking_off,
          check_tool_auto, check_tool_strict, check_json_schema, check_json_object, check_cjk,
          check_long_generation, check_cached_tokens, check_determinism, check_needle)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL,
                    help="endpoint root without /v1 (default: %(default)s, the local engine from bench/serve.sh)")
    ap.add_argument("--model", required=True, help="served model name")
    ap.add_argument("--reasoning-efforts", default=DEFAULT_REASONING_EFFORTS,
                    help="comma-separated reasoning_effort values, lowest first. Quick checks use the lowest; strict "
                         "tool and json_schema checks run at the highest and the lowest. '' sends no reasoning_effort "
                         "(default: %(default)s)")
    ap.add_argument("--thinking-off-kwargs", default=DEFAULT_THINKING_OFF_KWARGS,
                    help="chat_template_kwargs JSON that turns thinking off, for the leak check; '' skips it "
                         "(default: %(default)s)")
    ap.add_argument("--json-repeats", type=int, default=DEFAULT_JSON_REPEATS,
                    help="json_schema requests per effort level (default: %(default)s)")
    ap.add_argument("--json-max-tokens", type=int, default=DEFAULT_JSON_MAX_TOKENS,
                    help="max_tokens for json_schema requests; raise it to tell slow reasoning apart from output "
                         "that never closes (default: %(default)s)")
    ap.add_argument("--long-gen", type=int, default=DEFAULT_LONG_GEN_TOKENS,
                    help="tokens to force with ignore_eos; 0 skips (default: %(default)s)")
    ap.add_argument("--needle-contexts", default="",
                    help="comma-separated prompt lengths in tokens for needle-in-a-haystack checks; needs --tokenizer")
    ap.add_argument("--tokenizer", help="model directory or Hugging Face repo ID, used to build needle prompts")
    ap.add_argument("--trust-remote-code", action="store_true", help="allow custom tokenizer code")
    ap.add_argument("--out", help="write the results as JSON to this path")
    a = ap.parse_args()
    a.efforts = [e.strip() for e in a.reasoning_efforts.split(",") if e.strip()]
    a.low_effort = a.efforts[0] if a.efforts else None
    try:
        a.thinking_off_kwargs = json.loads(a.thinking_off_kwargs) if a.thinking_off_kwargs.strip() else None
    except ValueError as e:
        ap.error(f"--thinking-off-kwargs is not valid JSON: {e}")
    try:
        a.needle_contexts = [int(x) for x in a.needle_contexts.split(",") if x.strip()]
    except ValueError:
        ap.error("--needle-contexts takes comma-separated integers")
    if a.needle_contexts and not a.tokenizer:
        ap.error("--needle-contexts needs --tokenizer")
    if any(n <= NEEDLE_QUESTION_RESERVE_TOKENS for n in a.needle_contexts):
        ap.error(f"--needle-contexts values must be larger than {NEEDLE_QUESTION_RESERVE_TOKENS}")
    if a.json_repeats < 1:
        ap.error("--json-repeats must be at least 1")
    return a


def main():
    a = parse_args()
    b = Battery(a.base_url, a.model)
    for check_fn in CHECKS:
        try:
            check_fn(b, a)
        except Exception as e:  # noqa: BLE001
            b.record(check_fn.__name__.removeprefix("check_"), False, f"{type(e).__name__}: {e}")

    n_fail = sum(1 for x in b.results if x["status"] == "FAIL")
    n_warn = sum(1 for x in b.results if x["status"] == "WARN")
    print(f"\n=== request battery: {len(b.results)} checks, {n_fail} FAIL, {n_warn} WARN ===")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(b.results, f, indent=1, ensure_ascii=False)
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
