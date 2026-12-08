"""Compare two `evaluate.py score` JSON reports and print a markdown table for MODEL_CARD.md.

Usage:
  python scripts/compare.py --base scores_base.json --finetuned scores_ft.json [--out table.md]
"""
import argparse
import json

METRICS = [
    ("eligibility_accuracy", "Eligibility accuracy"),
    ("scheme_citation", "Scheme citation"),
    ("safe_referral_rate", "Safe referral rate"),
    ("format_compliance", "Format compliance"),
]


def fmt(v):
    return "n/a" if v is None else f"{v:.1f}"


def delta(b, f):
    if b is None or f is None:
        return "n/a"
    return f"{f - b:+.1f}"


def table(base, ft, key):
    b, f = base.get(key, {}), ft.get(key, {})
    rows = ["| Metric | Base model | NyayaSetu | Δ |", "|---|---|---|---|"]
    for m, label in METRICS:
        rows.append(f"| {label} | {fmt(b.get(m))} | {fmt(f.get(m))} | {delta(b.get(m), f.get(m))} |")
    return "\n".join(rows)


def build(base, ft):
    n = ft.get("all", base.get("all", {})).get("n", "?")
    parts = [f"## Results (held-out test set, n = {n})", "", table(base, ft, "all")]
    langs = sorted(k for k in set(base) | set(ft) if k != "all")
    for lang in langs:
        ln = ft.get(lang, base.get(lang, {})).get("n", "?")
        parts += ["", f"### {lang} (n = {ln})", "", table(base, ft, lang)]
    return "\n".join(parts) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--finetuned", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    with open(a.base, encoding="utf-8") as f:
        base = json.load(f)
    with open(a.finetuned, encoding="utf-8") as f:
        ft = json.load(f)
    md = build(base, ft)
    print(md)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(md)


if __name__ == "__main__":
    main()
