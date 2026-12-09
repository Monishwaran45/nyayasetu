"""Retrieval for NyayaSetu: hybrid dense (multilingual-e5) + BM25 search over data/rag/.

    from rag import Retriever
    r = Retriever()                       # loads data/rag/chunks.jsonl + embeddings.npy
    hits = r.search("question", k=3)      # list of chunk dicts with 'score'
    prompt_context = r.format(hits)

`python scripts/rag.py --eval data/eval/test_set.jsonl` reports retrieval recall@k: how often the
passage that the gold answer was written from (same source document) is among the top-k results.
"""
import argparse
import json
import os
import re

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAG = os.path.join(ROOT, "data", "rag")


def _tok(s):
    return re.findall(r"\w+", s.lower())


class Retriever:
    def __init__(self, rag_dir=RAG, model=None, alpha=0.7, device=None):
        self.chunks = [json.loads(l) for l in open(os.path.join(rag_dir, "chunks.jsonl"), encoding="utf-8")]
        self.emb = np.load(os.path.join(rag_dir, "embeddings.npy"))
        meta = json.load(open(os.path.join(rag_dir, "meta.json")))
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model or meta["model"], device=device)
        from rank_bm25 import BM25Okapi
        self.bm25 = BM25Okapi([_tok(c["text"]) for c in self.chunks])
        self.alpha = alpha  # weight of dense score; BM25 helps exact scheme names / numbers

    def search(self, query, k=3):
        q = self.model.encode(["query: " + query], normalize_embeddings=True)[0]
        dense = self.emb @ q
        sparse = np.asarray(self.bm25.get_scores(_tok(query)))
        if sparse.max() > 0:
            sparse = sparse / sparse.max()
        score = self.alpha * dense + (1 - self.alpha) * sparse
        top = np.argsort(-score)[:k]
        return [dict(self.chunks[i], score=float(score[i])) for i in top]

    @staticmethod
    def format(hits):
        return "\n\n".join(f"[{i + 1}] ({h['scheme']}) {h['text']}" for i, h in enumerate(hits))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default=os.path.join(ROOT, "data", "eval", "test_set.jsonl"))
    ap.add_argument("--alpha", type=float, default=0.7)
    args = ap.parse_args()
    r = Retriever(alpha=args.alpha)
    test = [json.loads(l) for l in open(args.eval, encoding="utf-8") if l.strip()]
    ks = (1, 3, 5)
    hit = {(lang, k, lvl): 0 for lang in ("all", "en", "hi", "ta") for k in ks for lvl in ("doc", "scheme")}
    n = {"all": 0, "en": 0, "hi": 0, "ta": 0}
    for ex in test:
        src = ex.get("source_file") or ""
        if not src:
            continue  # refusal / fake-scheme items have no source passage
        scheme = src.split("/")[2] if src.count("/") >= 3 else None
        res = r.search(ex["question"], k=max(ks))
        for lang in ("all", ex["lang"]):
            n[lang] += 1
            for k in ks:
                hit[(lang, k, "doc")] += any(h["source_file"] == src for h in res[:k])
                hit[(lang, k, "scheme")] += any(h["scheme"] == scheme for h in res[:k])
    print("recall@k (doc = exact source document, scheme = right scheme)")
    for lang in ("all", "en", "hi", "ta"):
        print(lang, " ".join(f"@{k} doc {100 * hit[(lang, k, 'doc')] / n[lang]:.1f} scheme "
                             f"{100 * hit[(lang, k, 'scheme')] / n[lang]:.1f}" for k in ks))


if __name__ == "__main__":
    main()
