#!/usr/bin/env python3
"""Print a Markdown table comparing quality_probe.py outputs side by side."""
import argparse
import json

CONTENT_PREVIEW_CHARS = 70


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="+", metavar="LABEL=PATH", help="a quality_probe.py output file and its column label")
    a = ap.parse_args()
    runs = {}
    for arg in a.runs:
        if "=" not in arg:
            ap.error(f"expected LABEL=PATH, got {arg!r}")
        lbl, p = arg.split("=", 1)
        with open(p) as f:
            d = json.load(f)
        items = d if isinstance(d, list) else d.get("results", d.get("items"))
        runs[lbl] = {x["id"]: x for x in items}
    labels = list(runs)
    ids = list(runs[labels[0]])
    print("| id | " + " | ".join(f"{l} (tok, s)" for l in labels) + " | same content |")
    print("|---|" + "---|" * (len(labels) + 1))
    same = 0
    for i in ids:
        cells = []
        for l in labels:
            x = runs[l].get(i, {})
            cells.append(f"{(x.get('content') or '')[:CONTENT_PREVIEW_CHARS]!r} ({x.get('completion_tokens')}, {x.get('seconds')})")
        eq = len({(runs[l].get(i, {}).get("content") or "").strip() for l in labels}) == 1
        same += eq
        print(f"| {i} | " + " | ".join(cells) + f" | {'yes' if eq else 'no'} |")
    print(f"\nidentical content: {same}/{len(ids)}")


if __name__ == "__main__":
    main()
