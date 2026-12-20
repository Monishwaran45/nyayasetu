---
language: [en, hi, ta]
license: apache-2.0
tags: [adaption, government-schemes, india, legal-aid, multilingual, lora, peft, rag, retrieval-augmented-generation]
base_model: Qwen/Qwen3.5-4B
library_name: peft
pipeline_tag: text-generation
model-index:
- name: nyayasetu-qwen3.5-4b-rag
  results:
  - task:
      type: text-generation
      name: Government-scheme eligibility QA with retrieval (en/hi/ta)
    dataset:
      type: custom
      name: NyayaSetu held-out test set (309 questions)
    metrics:
      - type: eligibility_accuracy
        value: 51.7
        name: Eligibility Accuracy
      - type: scheme_citation
        value: 47.9
        name: Scheme Citation
      - type: safe_referral_rate
        value: 84.0
        name: Safe Referral Rate
      - type: format_compliance
        value: 86.4
        name: Format Compliance
---

# NyayaSetu-RAG: retrieval-trained government-scheme assistant (round 2)

This is the second round of [NyayaSetu](https://huggingface.co/Helllbos/nyayasetu-qwen3.5-4b). It is trained to
**read excerpts from official government documents** placed in its prompt, and answers in English, Hindi or Tamil
whether a citizen qualifies for a scheme. Every answer ends with machine-readable `VERDICT:` and `SCHEME:` lines.
It refers legal disputes to free legal aid and refuses OTP or Aadhaar scams.

| | |
|---|---|
| Round 1 (main model, no retrieval needed) | [Helllbos/nyayasetu-qwen3.5-4b](https://huggingface.co/Helllbos/nyayasetu-qwen3.5-4b) |
| Code, retrieval index, data, predictions | [github.com/Monishwaran45/nyayasetu](https://github.com/Monishwaran45/nyayasetu) |
| Same weights on Kaggle | [hellboyyy/nyayasetu-qwen35-4b, variant `rag-adapter`](https://www.kaggle.com/models/hellboyyy/nyayasetu-qwen35-4b) |
| Evaluation run | [nyayasetu-r2-eval](https://www.kaggle.com/code/hellboyyy/nyayasetu-r2-eval) |

## Results (same 309 held-out questions, 103 per language)

| Metric | Base Qwen3.5-4B | Round 1 | Round 2, no retrieval | **Round 2 + retrieval (this model)** |
|---|---|---|---|---|
| Eligibility accuracy | 47.4 | 50.9 | 49.6 | **51.7** |
| Scheme citation | 38.0 | 44.9 | 44.0 | **47.9** |
| Safe referral rate | 64.0 | 76.0 | 68.0 | **84.0** |
| Format compliance | 75.7 | 83.2 | 80.3 | **86.4** |

Gains of round 2 + retrieval over the base model: eligibility accuracy +4.3, scheme citation +9.9, safe referral
+20.0 and format compliance +10.7.

Eligibility accuracy by language:

| | Base | Round 1 | Round 2 + retrieval |
|---|---|---|---|
| English | 55.1 | 53.8 | 53.8 (scheme citation 52.6, format 98.1) |
| Hindi | 51.3 | **61.5** | 53.8 |
| Tamil | 35.9 | 37.2 | **47.4** |

How to read these results:
- Use this model **with retrieval**. Without retrieval it is slightly weaker than round 1.
- Tamil improves most, with eligibility accuracy +10.2 over round 1. Hindi is better with round 1: English
  excerpts in front of a Hindi question appear to disturb the Hindi answer.
- The base model was not evaluated with retrieval, so part of the gain over the base may come from retrieval
  itself rather than from the round-2 training.

![All four systems on the four metrics](https://raw.githubusercontent.com/Monishwaran45/nyayasetu/main/docs/images/compare_overall.png)

![By language](https://raw.githubusercontent.com/Monishwaran45/nyayasetu/main/docs/images/compare_by_language.png)

## How it was trained

- **Data:** the same 2,588 NyayaSetu pairs as round 1, built with Adaption Adaptive Data (Forge, Blueprint,
  Expand, Localize, Invent). For 60 % of the rows (1,552), the top 3 passages retrieved from the 32 official
  documents were placed in front of the question
  ([scripts/build_rag_train.py](https://github.com/Monishwaran45/nyayasetu/blob/main/scripts/build_rag_train.py)).
  There is no overlap with the test set.
- **Training:** AutoScientist instruction tuning on `Qwen/Qwen3.5-4B`, 3 iterations, LoRA r 16. Validation loss
  was 1.86 (round 1: 1.92), and the AutoScientist win rate was 45.8 % (round 1: 45.5 %).
- **Retrieval:** 1,663 English passages from 32 official documents, searched with `intfloat/multilingual-e5-base`
  dense scores plus BM25. It finds the right scheme in the top 3 for 91.8 % of test questions.

## Quick start (with retrieval)

```bash
git clone https://github.com/Monishwaran45/nyayasetu && cd nyayasetu
pip install -U transformers accelerate peft sentence-transformers rank_bm25
```

```python
import sys, torch
sys.path.insert(0, "scripts")
from rag import Retriever
from transformers import AutoModelForImageTextToText, AutoTokenizer
from peft import PeftModel

base = AutoModelForImageTextToText.from_pretrained("Qwen/Qwen3.5-4B", torch_dtype="auto", device_map="auto")
model = PeftModel.from_pretrained(base, "Helllbos/nyayasetu-qwen3.5-4b-rag").merge_and_unload().eval()
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
retriever = Retriever()  # uses data/rag/ from the repo

SYSTEM = ("You are NyayaSetu, an assistant for Indian government schemes and citizen rights. "
          "Answer in the user's language. Do not give binding legal advice; refer to a lawyer or "
          "the official office when needed. End with two lines:\n"
          "VERDICT: eligible | not_eligible | refer\nSCHEME: <scheme name or none>")
RAG_PROMPT = ("Official scheme rules (excerpts from government documents):\n\n{ctx}\n\n"
              "Use these excerpts when they are relevant. If they do not cover the question, say so and refer the "
              "person to the official office. Do not invent rules.\n\nQuestion: {q}")

def ask(question, k=3):
    hits = retriever.search(question[:600], k=k)
    for h in hits:
        h["text"] = " ".join(h["text"].split()[:90])
    user = RAG_PROMPT.format(ctx=Retriever.format(hits), q=question)
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    ids = tok(prompt, return_tensors="pt").input_ids.to(model.device)
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=384, do_sample=False)
    return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)

print(ask("I am 35, a daily-wage worker earning Rs 12,000 a month. Can I join PM-SYM pension?"))
```

Load the base model with `AutoModelForImageTextToText`. The adapter was trained on the full Qwen3.5 image-text
model, so its weight names only match that class.

## Limitations

- **Research prototype.** About half of eligibility verdicts are right (51.7 %). The model can still state wrong
  rules. Always confirm on the official scheme portal.
- Hindi is weaker with retrieval than round 1 without it. For Hindi, prefer round 1.
- The retrieval index covers 32 central-scheme documents and no state schemes. Rules change, so rebuild the
  index with `scripts/rag_build.py` when sources are updated.
- Information only, not legal advice. Never share an Aadhaar number, OTP or bank details.
