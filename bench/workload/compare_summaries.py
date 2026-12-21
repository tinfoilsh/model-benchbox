#!/usr/bin/env python3
"""Print a Markdown table comparing replay.py .summary.json files, one row per run."""
import argparse
import json


def load(p):
    with open(p) as f:
        s = json.load(f)["summary"]
    ms = lambda x: (x or 0) * 1000  # noqa: E731
    load_ = f"rate={s.get('rate')}" if s.get("mode") == "poisson" else f"C={s.get('concurrency')}"
    return {
        "mode": f"{s.get('mode')} {load_} hit={s.get('hit_rate_target')}",
        "ok/err": f"{s.get('ok')}/{s.get('errors')}",
        "rps": round(s.get("achieved_rps") or 0, 3),
        "hit": round(s.get("engine_prefix_hit_rate") or 0, 3),
        "ttft p50": round(s["ttft"].get("p50", 0), 2),
        "ttft p95": round(s["ttft"].get("p95", 0), 2),
        "itl50 p50 ms": round(ms(s["itl_req_p50"].get("p50")), 1),
        "itl50 p95 ms": round(ms(s["itl_req_p50"].get("p95")), 1),
        "tpot p50 ms": round(ms(s["tpot"].get("p50")), 1),
        "tpot p95 ms": round(ms(s["tpot"].get("p95")), 1),
        "e2e p50": round(s["e2e"].get("p50", 0), 1),
        "e2e p95": round(s["e2e"].get("p95", 0), 1),
        "out tok/s": round(s.get("output_tok_per_s") or 0, 0),
        "in tok/s": round((s.get("input_tokens") or 0) / (s.get("wall_s") or 1), 0),
        "preempt": s.get("preemptions"),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="+", metavar="LABEL=PATH", help="a replay.py .summary.json file and its row label")
    a = ap.parse_args()
    rows = []
    for arg in a.runs:
        if "=" not in arg:
            ap.error(f"expected LABEL=PATH, got {arg!r}")
        label, path = arg.split("=", 1)
        rows.append((label, load(path)))
    keys = list(rows[0][1].keys())
    print("| run | " + " | ".join(keys) + " |")
    print("|---|" + "---|" * len(keys))
    for label, r in rows:
        print(f"| {label} | " + " | ".join(str(r[k]) for k in keys) + " |")


if __name__ == "__main__":
    main()
