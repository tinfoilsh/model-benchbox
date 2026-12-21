# Candidate checks and workload replay

These Python tools check a candidate model deployment before it takes traffic. Each one talks to an OpenAI-compatible vLLM endpoint and sends `TINFOIL_API_KEY` as a bearer token when it is set.

> [!WARNING]
> Point these tools only at lab replicas that you deployed for testing, never at routed or production endpoints. `replay.py` is a load test. The battery forces long generations with `ignore_eos`, and its long-context checks send prompts that fill the context window.

| Tool | What it does |
|------|--------------|
| [`request_battery.py`](request_battery.py) | Runs a fixed set of correctness checks and prints PASS, FAIL, or WARN for each |
| [`quality_probe.py`](quality_probe.py) | Saves deterministic outputs for a fixed prompt set, so two builds can be compared |
| [`compare_probes.py`](compare_probes.py) | Prints probe outputs from several runs side by side |
| [`replay.py`](replay.py) | Replays a production-shaped workload from a fingerprint file and records TTFT, ITL, TPOT, and end-to-end latency |
| [`compare_summaries.py`](compare_summaries.py) | Prints a table comparing several replay runs |

## Running from the benchbox

The image ships these scripts at `/workspace/bench/workload/` with everything they need (`requests`, `aiohttp`, and `transformers` come with vLLM). `TINFOIL_API_KEY` is injected from the container's secrets.

`--base-url` defaults to `http://localhost:8001`, the local engine that [`../serve.sh`](../serve.sh) starts. For a remote lab replica, pass its root URL without `/v1`:

```bash
cd /workspace/bench/workload
BASE_URL=https://<name>.<org>.containers.tinfoil.dev
OUT=/workspace/results/<run-id>
mkdir -p "$OUT"
```

`--tokenizer` takes a model directory or a Hugging Face repo ID (gated repos read `HF_TOKEN`). Add `--trust-remote-code` for tokenizers that ship custom code. The `/workspace` filesystem is a ramdisk, so [save results out](../../README.md#save-results-out) before redeploying.

## request_battery.py

```bash
python3 request_battery.py --base-url "$BASE_URL" --model gpt-oss-120b \
    --tokenizer openai/gpt-oss-120b --needle-contexts 32000,120000 \
    --out "$OUT/battery.json"
```

The battery exits 1 if any check fails. Checks marked WARN below are reported but never fail the run.

| Check | Passes when |
|-------|-------------|
| health, models | `/health` returns 200 and `/v1/models` lists `--model` |
| chat non-stream, usage | The reply has content without `</think>`, and usage reports prompt and completion tokens |
| chat stream | Content chunks arrive and the stream ends with usage |
| reasoning effort | Every level in `--reasoning-efforts` is accepted; WARN if the lowest level uses more completion tokens than the highest |
| thinking off (WARN) | With the `--thinking-off-kwargs` chat template arguments, no `<think>` tags appear in the content. A template that ignores the toggle while the reasoning parser honors it leaks reasoning into the content ([vLLM #54744](https://github.com/vllm-project/vllm/issues/54744)). |
| tool call auto | `tool_choice: auto` produces a parsed `get_weather` call with a `city` argument |
| strict tool | A `strict: true` tool with `tool_choice: required` returns exactly the schema's arguments, at the highest and lowest effort |
| json_schema | All `--json-repeats` sampled requests return valid JSON for a strict schema, at the highest and lowest effort. Failures report how many hit `--json-max-tokens`. Structured output with speculative decoding has failed intermittently upstream ([vLLM #46118](https://github.com/vllm-project/vllm/issues/46118), [#49694](https://github.com/vllm-project/vllm/issues/49694)). |
| json_object | `response_format: json_object` returns a JSON object |
| CJK output | Korean, Chinese, and Japanese replies contain no U+FFFD, which marks invalid UTF-8 byte tokens from some quantized checkpoints ([vLLM #54150](https://github.com/vllm-project/vllm/issues/54150)) |
| long generation | `--long-gen` tokens are generated with `ignore_eos` |
| cached tokens | A repeated prompt reports `prompt_tokens_details.cached_tokens`; the server needs prefix caching and `--enable-prompt-tokens-details` |
| greedy determinism (WARN) | Two runs at temperature 0 with a fixed seed return the same content |
| needle | The model finds a number hidden mid-prompt at each length in `--needle-contexts`; needs `--tokenizer` |

Useful flags:

- `--reasoning-efforts low,medium,high` lists the levels the model's chat template accepts, lowest first. Quick checks use the lowest. Pass `''` for models without reasoning effort.
- `--thinking-off-kwargs '{"thinking": false}'` matches templates that use a different switch. Pass `''` to skip the check.
- `--json-repeats 20 --json-max-tokens 20000` tells slow reasoning apart from JSON output that never closes.
- `--long-gen 0` skips the long generation.

## quality_probe.py and compare_probes.py

The probe sends 12 short prompts (arithmetic, code, facts, summary, JSON extraction, CJK, a syllogism, a tool decision) at temperature 0 with a fixed seed. Run it on two builds, such as two quantizations of the same model, and compare:

```bash
python3 quality_probe.py --base-url "$BASE_URL" --model gpt-oss-120b --label build-a --out "$OUT/probe_a.json"
python3 quality_probe.py --base-url "$OTHER_URL" --model gpt-oss-120b --label build-b --out "$OUT/probe_b.json"
python3 compare_probes.py A="$OUT/probe_a.json" B="$OUT/probe_b.json"
```

`--reasoning-effort` defaults to `low`; pass `''` to send none. The comparison is a quick read, not a score: different wording with the same answer is fine.

## replay.py and compare_summaries.py

The replay samples prompt and output lengths from the histograms in a fingerprint file, shares prompt prefixes across a set of pools to reach a target prefix-cache hit rate, and sends streaming chat completions. It forces each output length with `ignore_eos`.

```bash
# Check the request shape first; this sends no requests
python3 replay.py --fingerprint fingerprint.json --model gpt-oss-120b \
    --tokenizer openai/gpt-oss-120b --max-model-len 131072 --dry-run

# Open loop: Poisson arrivals for 10 minutes
python3 replay.py --fingerprint fingerprint.json --base-url "$BASE_URL" --model gpt-oss-120b \
    --tokenizer openai/gpt-oss-120b --max-model-len 131072 \
    --mode poisson --rate 0.5 --duration 600 --pool-seed 1 --seed 2 --out "$OUT/poisson"

# Closed loop: 16 requests in flight
python3 replay.py --fingerprint fingerprint.json --base-url "$BASE_URL" --model gpt-oss-120b \
    --tokenizer openai/gpt-oss-120b --max-model-len 131072 \
    --mode concurrency --concurrency 16 --num-requests 400 --pool-seed 1 --seed 3 --out "$OUT/c16"

python3 compare_summaries.py poisson="$OUT/poisson.summary.json" c16="$OUT/c16.summary.json"
```

- `--rate` and `--hit-rate` default to the fingerprint's `arrival.mean_rps` and `prefix_cache_hit_rate`. Pass `--hit-rate 0` for cold prompts.
- Keep `--pool-seed` fixed across runs and vary `--seed`. The shared prefixes then stay warm, but no full prompt repeats. Reusing `--seed` makes every prompt a full cache hit on the second run.
- `--out PREFIX` writes one JSON line per request to `PREFIX.jsonl` and the arguments, summary, and `/metrics` snapshots to `PREFIX.summary.json`.
- The engine prefix hit rate and preemption count come from `/metrics` before and after the run. They are only meaningful when the endpoint is a single replica that nothing else is using.
- By default the smallest buckets (prompts up to 20 tokens, single-token outputs) are skipped because they mostly hold health checks. Pass `--include-probes` to keep them.

## Fingerprint format

A fingerprint is a JSON file. Only the two histograms are required, and unknown keys are ignored. The numbers below are illustrative:

```json
{
  "prompt_bucket_cumulative": {
    "1": 0, "2": 0, "5": 0, "10": 0, "20": 0, "50": 10, "100": 40, "200": 120,
    "500": 300, "1000": 520, "2000": 700, "5000": 860, "10000": 950, "20000": 990, "+Inf": 1000
  },
  "generation_bucket_cumulative": {
    "1": 0, "2": 0, "5": 20, "10": 50, "20": 100, "50": 250, "100": 450, "200": 650,
    "500": 850, "1000": 950, "2000": 990, "+Inf": 1000
  },
  "prefix_cache_hit_rate": 0.5,
  "arrival": {"mean_rps": 1.0},
  "baseline_latency": {
    "ttft": {"p50": 0.4, "p95": 1.5, "p99": 3.0},
    "itl": {"p50": 0.02, "p95": 0.05, "p99": 0.1},
    "e2e": {"p50": 5.0, "p95": 20.0, "p99": 40.0}
  },
  "slo": {"ttft_p95_s": 2.0, "itl_p95_s": 0.06}
}
```

| Key | Meaning |
|-----|---------|
| `prompt_bucket_cumulative`, `generation_bucket_cumulative` | Cumulative request counts per bucket upper edge in tokens, like a Prometheus histogram. Keys are the `le` values (`"1"` or `"1.0"`) plus `"+Inf"`. Counts may be fractional. |
| `prefix_cache_hit_rate` | Optional default for `--hit-rate` |
| `arrival.mean_rps` | Optional default for `--rate` |
| `baseline_latency` | Optional p50, p95, and p99 for `ttft`, `itl`, and `e2e` in seconds, printed next to the replay's numbers |
| `slo` | Optional `ttft_p95_s` and `itl_p95_s` thresholds in seconds; the replay prints PASS or FAIL against them |

To build one from a vLLM deployment's Prometheus metrics over a window such as `[7d]`:

| Key | Query |
|-----|-------|
| `prompt_bucket_cumulative` | `sum by (le) (increase(vllm:request_prompt_tokens_bucket[<window>]))` |
| `generation_bucket_cumulative` | `sum by (le) (increase(vllm:request_generation_tokens_bucket[<window>]))` |
| `prefix_cache_hit_rate` | `sum(increase(vllm:prefix_cache_hits_total[<window>])) / sum(increase(vllm:prefix_cache_queries_total[<window>]))` |
| `arrival.mean_rps` | `sum(rate(vllm:request_success_total[<window>]))` |
| `baseline_latency` | `histogram_quantile(<q>, sum by (le) (rate(<histogram>_bucket[<window>])))` with `<q>` of 0.5, 0.95, and 0.99, for `vllm:time_to_first_token_seconds`, `vllm:inter_token_latency_seconds`, and `vllm:e2e_request_latency_seconds` |

Prometheus measures ITL per token, while the replay reports the spread of each request's median ITL, so read the ITL comparison as approximate. The two histograms are sampled independently, which loses any link between prompt and output length.
