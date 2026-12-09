"""Round 2 training data: teach NyayaSetu to read official rule excerpts.

For a fixed 60 % of data/train.jsonl rows, retrieves the top-K official passages for the row's
question (scripts/rag.py) and wraps the prompt in RAG_PROMPT; the other 40 % stay plain, so the model
still answers without retrieval. Answers are unchanged. Writes data/train_rag.jsonl.

Usage: python scripts/build_rag_train.py [--frac 0.6] [--k 3]
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rag import Retriever  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Must match the evaluation notebook (notebooks/eval_rag_kaggle.ipynb).
RAG_PROMPT = ("Official scheme rules (excerpts from government documents):\n\n{ctx}\n\n"
              "Use these excerpts when they are relevant. If they do not cover the question, say so and refer the "
              "person to the official office. Do not invent rules.\n\nQuestion: {q}")
PASSAGE_WORDS = 90  # keep prompts short (the first RAG eval ran out of GPU memory)


def context(retriever, query, k):
    hits = retriever.search(query[:600], k=k)
    for h in hits:
        h["text"] = " ".join(h["text"].split()[:PASSAGE_WORDS])
    return Retriever.format(hits)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frac", type=float, default=0.6)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "data", "train.jsonl"), encoding="utf-8")]
    rng = random.Random(args.seed)
    pick = set(rng.sample(range(len(rows)), int(args.frac * len(rows))))
    r = Retriever()
    out = []
    for i, row in enumerate(rows):
        if i in pick:
            row = {"prompt": RAG_PROMPT.format(ctx=context(r, row["prompt"], args.k), q=row["prompt"]),
                   "completion": row["completion"]}
        out.append(row)
    path = os.path.join(ROOT, "data", "train_rag.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for row in out:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(out)} rows ({len(pick)} with retrieved context) to {path}")


if __name__ == "__main__":
    main()
