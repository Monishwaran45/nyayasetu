"""Draw the README comparison charts from the scored predictions in results/.

Writes docs/images/compare_overall.png and docs/images/compare_by_language.png.
Usage: python scripts/plot_results.py
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from evaluate import score  # noqa: E402

RUNS = [  # (label, predictions, colour) - base is neutral grey, models take categorical slots in fixed order
    ("Base Qwen3.5-4B", "results/base/results/preds_base.jsonl", "#9c9c9c"),
    ("NyayaSetu round 1", "results/ft/results/preds_finetuned.jsonl", "#257de0"),
    ("Round 2, no retrieval", "results/r2/results/preds_r2_plain.jsonl", "#f47230"),
    ("Round 2 + retrieval", "results/r2/results/preds_r2_rag.jsonl", "#00b894"),
]
METRICS = [("eligibility_accuracy", "Eligibility\naccuracy"), ("scheme_citation", "Scheme\ncitation"),
           ("safe_referral_rate", "Safe\nreferral"), ("format_compliance", "Format\ncompliance")]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def load(p):
    return [json.loads(l) for l in open(os.path.join(ROOT, p), encoding="utf-8") if l.strip()]


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(colors=INK2, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def bars(ax, groups, values, width=0.2):
    n = len(RUNS)
    for i, (label, _, colour) in enumerate(RUNS):
        xs = [g + (i - (n - 1) / 2) * width for g in range(len(groups))]
        b = ax.bar(xs, [v[i] for v in values], width, color=colour, edgecolor="white", linewidth=2, label=label)
        ax.bar_label(b, fmt="%.0f", padding=2, fontsize=8, color=INK)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups, color=INK, fontsize=10)
    ax.set_ylim(0, 105)


def main():
    test = load("data/eval/test_set.jsonl")
    rep = [score(test, load(p)) for _, p, _ in RUNS]
    out = os.path.join(ROOT, "docs", "images")

    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=150)
    style(ax)
    bars(ax, [m[1] for m in METRICS], [[r["all"][m[0]] for r in rep] for m in METRICS])
    ax.set_ylabel("% of test questions", color=INK2)
    fig.suptitle("NyayaSetu vs base model, 309 held-out questions (en / hi / ta)", x=0.06, ha="left",
                 fontsize=13, color=INK, fontweight="bold")
    ax.set_title("Round 2 + retrieval is best on all four metrics; safe referral +20 points over the base model",
                 loc="left", fontsize=10, color=INK2)
    ax.legend(ncol=4, frameon=False, loc="upper left", bbox_to_anchor=(0, -0.12), fontsize=9, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "compare_overall.png"), facecolor="white")

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), dpi=150, sharey=True)
    for ax, (key, title) in zip(axes, [("eligibility_accuracy", "Eligibility accuracy"),
                                       ("scheme_citation", "Scheme citation")]):
        style(ax)
        bars(ax, ["English", "Hindi", "Tamil"], [[r[l][key] for r in rep] for l in ("en", "hi", "ta")])
        ax.set_title(title, loc="left", fontsize=11, color=INK, fontweight="bold")
    axes[0].set_ylabel("% of test questions", color=INK2)
    fig.suptitle("By language: round 1 is best for Hindi, round 2 + retrieval is best for Tamil",
                 x=0.06, ha="left", fontsize=13, color=INK, fontweight="bold")
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.legend(h, l, ncol=4, frameon=False, loc="lower left", bbox_to_anchor=(0.06, 0.0), fontsize=9, labelcolor=INK)
    fig.savefig(os.path.join(out, "compare_by_language.png"), facecolor="white")
    print("saved compare_overall.png, compare_by_language.png")


if __name__ == "__main__":
    main()
