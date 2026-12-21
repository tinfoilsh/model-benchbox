#!/usr/bin/env python3
"""Small deterministic quality probe (temperature 0, fixed seed).

Runs a fixed prompt set against an endpoint and saves prompts and outputs, so
the same set can be replayed on another quantization or build and compared
with compare_probes.py. Sends TINFOIL_API_KEY as a bearer token when it is set.
"""
import argparse
import json
import os
import time

import requests

API_KEY_ENV = "TINFOIL_API_KEY"
DEFAULT_BASE_URL = "http://localhost:8001"
DEFAULT_REASONING_EFFORT = "low"
PROBE_SEED = 7
PROBE_MAX_TOKENS = 2000
REQUEST_TIMEOUT_S = 600
ERROR_BODY_CHARS = 300
PREVIEW_CHARS = 90

PROMPTS = [
    ("arith_1", "Compute 4839 * 27 and then subtract 1,918. Give only the final integer."),
    ("arith_2", "A train leaves at 09:47 and arrives at 14:03 the same day. How many minutes is the journey? Answer with the number only."),
    ("code_1", "Write a Python function `is_anagram(a, b)` that returns True if two strings are anagrams ignoring case and spaces. Return only the code."),
    ("code_2", "What does this Go snippet print? `x := []int{1,2,3}; y := x[:2]; y = append(y, 9); fmt.Println(x)` Answer with the printed value only."),
    ("fact_1", "Which element has atomic number 26? Answer with the element name only."),
    ("fact_2", "In what year did the Apollo 11 mission land on the Moon? Answer with the year only."),
    ("summary_1", "Summarize in exactly three sentences: Confidential computing protects data in use by performing computation in a hardware-based, attested trusted execution environment. Unlike encryption at rest or in transit, it keeps memory encrypted while the CPU or GPU is processing it, and remote attestation lets a client verify the exact software running inside before sending data. This makes it possible to run inference on sensitive inputs without exposing them to the infrastructure operator."),
    ("json_1", "Extract the fields into JSON with keys name, city, age (integer): 'Maria Hernandez, 34, lives in Lisbon and works as an architect.' Return only the JSON object."),
    ("cjk_ko", "서울의 인구는 대략 얼마입니까? 한 문장으로 답해 주세요."),
    ("cjk_zh", "请用一句话解释什么是机密计算。"),
    ("reason_1", "If all bloops are razzies and all razzies are lazzies, are all bloops definitely lazzies? Answer yes or no, then one sentence of justification."),
    ("tool_1", "You have a tool `get_weather(city)`. The user asks: 'Should I bring an umbrella in Berlin tomorrow?' Decide whether to call the tool. Reply with exactly `CALL get_weather(\"Berlin\")` or `NO_CALL`."),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL,
                    help="endpoint root without /v1 (default: %(default)s, the local engine from bench/serve.sh)")
    ap.add_argument("--model", required=True, help="served model name")
    ap.add_argument("--label", required=True, help="name for this run in comparisons, such as the build or quantization")
    ap.add_argument("--out", required=True, help="write the outputs as JSON to this path")
    ap.add_argument("--reasoning-effort", default=DEFAULT_REASONING_EFFORT,
                    help="reasoning_effort to send; '' sends none (default: %(default)s)")
    a = ap.parse_args()
    session = requests.Session()
    key = os.environ.get(API_KEY_ENV, "").strip()
    if key:
        session.headers["Authorization"] = "Bearer " + key
    effort = {"reasoning_effort": a.reasoning_effort} if a.reasoning_effort else {}
    results = []
    for pid, prompt in PROMPTS:
        t0 = time.perf_counter()
        rec = {"id": pid, "prompt": prompt}
        try:
            r = session.post(a.base_url.rstrip("/") + "/v1/chat/completions", json={
                "model": a.model, "messages": [{"role": "user", "content": prompt}],
                "temperature": 0, "seed": PROBE_SEED, "max_tokens": PROBE_MAX_TOKENS, **effort,
            }, timeout=REQUEST_TIMEOUT_S)
        except requests.RequestException as e:
            rec.update({"status": None, "error": f"{type(e).__name__}: {e}"[:ERROR_BODY_CHARS]})
        else:
            rec["status"] = r.status_code
            if r.status_code == 200:
                j = r.json()
                m = j["choices"][0]["message"]
                rec.update({
                    "content": m.get("content"),
                    "reasoning_len": len(m.get("reasoning") or m.get("reasoning_content") or ""),
                    "completion_tokens": j.get("usage", {}).get("completion_tokens"),
                    "finish_reason": j["choices"][0].get("finish_reason"),
                })
            else:
                rec["error"] = r.text[:ERROR_BODY_CHARS]
        dt = time.perf_counter() - t0
        rec["seconds"] = round(dt, 2)
        results.append(rec)
        shown = rec.get("content") if "error" not in rec else rec["error"]
        print(f"{pid:10} {rec['status']} {dt:5.1f}s tok={rec.get('completion_tokens')} -> {str(shown)[:PREVIEW_CHARS]!r}",
              flush=True)
    with open(a.out, "w") as f:
        json.dump({"label": a.label, "model": a.model, "reasoning_effort": a.reasoning_effort, "results": results},
                  f, indent=1, ensure_ascii=False)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
