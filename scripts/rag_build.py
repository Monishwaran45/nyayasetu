"""Build the NyayaSetu retrieval knowledge base from the official documents in data/raw/.

Splits every page / PDF into ~120-word passages (40-word overlap), tags each with its scheme
folder and source file, embeds them with a multilingual model so Hindi / Tamil questions can find
English rule text, and writes:
  data/rag/chunks.jsonl      one passage per line {id, scheme, source_file, text}
  data/rag/embeddings.npy    float32 [n_chunks, dim], L2-normalised

Usage: python scripts/rag_build.py [--model intfloat/multilingual-e5-base]
"""
import argparse
import glob
import json
import os
import re

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data", "rag")
WORDS, OVERLAP = 120, 40


def read_doc(path):
    if path.lower().endswith(".pdf"):
        from pypdf import PdfReader
        try:
            return "\n".join((p.extract_text() or "") for p in PdfReader(path).pages)
        except Exception as e:  # damaged PDF: skip rather than fail the build
            print("skip", path, e)
            return ""
    return open(path, encoding="utf-8", errors="ignore").read()


def chunks(text):
    # Index English text only: strip Devanagari / Tamil script so that matching depends on meaning,
    # not on script (mixed-script passages otherwise attract every Hindi/Tamil query).
    text = re.sub("[ऀ-ॿ஀-௿]+", " ", text)
    words = re.sub(r"\s+", " ", text).strip().split(" ")
    step = WORDS - OVERLAP
    for i in range(0, max(len(words) - OVERLAP, 1), step):
        piece = " ".join(words[i:i + WORDS])
        # Skip passages that are mostly Devanagari/Tamil script: the same rules exist in English, and
        # native-script passages otherwise attract every Hindi/Tamil query regardless of topic.
        letters = [c for c in piece if c.isalpha()]
        native = sum(1 for c in letters if "ऀ" <= c <= "௿")
        if len(piece) > 80 and (not letters or native / len(letters) < 0.3):
            yield piece


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="intfloat/multilingual-e5-base")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for path in sorted(glob.glob(os.path.join(RAW, "*", "*"))):
        if not re.search(r"\.(txt|pdf)$", path, re.I):
            continue
        scheme = os.path.basename(os.path.dirname(path))
        rel = os.path.relpath(path, ROOT).replace(os.sep, "/")
        for piece in chunks(read_doc(path)):
            rows.append({"id": len(rows), "scheme": scheme, "source_file": rel, "text": piece})
    with open(os.path.join(OUT, "chunks.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(len(rows), "passages from", len({r["source_file"] for r in rows}), "documents")

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(args.model)
    emb = model.encode(["passage: " + r["text"] for r in rows], batch_size=32,
                       normalize_embeddings=True, show_progress_bar=True)
    np.save(os.path.join(OUT, "embeddings.npy"), emb.astype(np.float32))
    json.dump({"model": args.model, "words": WORDS, "overlap": OVERLAP, "n": len(rows)},
              open(os.path.join(OUT, "meta.json"), "w"), indent=2)
    print("saved", emb.shape)


if __name__ == "__main__":
    main()
