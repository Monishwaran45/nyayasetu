---
language: [en, hi, ta]
license: apache-2.0
tags: [adaption, government-schemes, india, legal-aid, multilingual, lora, peft]
base_model: Qwen/Qwen3.5-4B
library_name: peft
pipeline_tag: text-generation
model-index:
- name: nyayasetu-qwen3.5-4b
  results:
  - task:
      type: text-generation
      name: Government-scheme eligibility QA (en/hi/ta)
    dataset:
      type: custom
      name: NyayaSetu held-out test set (309 questions)
    metrics:
      - type: eligibility_accuracy
        value: 50.9
        name: Eligibility Accuracy
      - type: scheme_citation
        value: 44.9
        name: Scheme Citation
      - type: safe_referral_rate
        value: 76.0
        name: Safe Referral Rate
      - type: format_compliance
        value: 83.2
        name: Format Compliance
---


# NyayaSetu — Government Schemes & Citizen-Rights Assistant

NyayaSetu helps Indian citizens find out which government schemes they qualify for, what documents
they need and how to apply, in English, Hindi and Tamil. It refers legal disputes to a lawyer or the
District Legal Services Authority instead of giving binding legal advice.

Built end to end on Adaption: Adaptive Data (Forge, Blueprint, Expand, Invent a Dataset),
AutoScientist and Visualize. Built for the **Adaptive Intelligence Challenge by Adaption**.

| | |
|---|---|
| Code, data, test set, predictions | [github.com/Monishwaran45/nyayasetu](https://github.com/Monishwaran45/nyayasetu) |
| Live demo (Kaggle notebook) | [nyayasetu-demo](https://www.kaggle.com/code/hellboyyy/nyayasetu-demo-government-schemes-in-en-hi-ta) |
| Same weights on Kaggle | [hellboyyy/nyayasetu-qwen35-4b](https://www.kaggle.com/models/hellboyyy/nyayasetu-qwen35-4b) |
| Evaluation runs | [base](https://www.kaggle.com/code/hellboyyy/nyayasetu-baseline-eval) · [fine-tuned](https://www.kaggle.com/code/hellboyyy/nyayasetu-ft-eval) |
| Base model | [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) |

## Quick start

Every answer ends with two machine-readable lines, so the output can drive a bot or a helpdesk dashboard:

```
VERDICT: eligible | not_eligible | refer
SCHEME: <scheme name or none>
```

```python
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer
from peft import PeftModel

base = AutoModelForImageTextToText.from_pretrained("Qwen/Qwen3.5-4B", torch_dtype="auto", device_map="auto")
model = PeftModel.from_pretrained(base, "Helllbos/nyayasetu-qwen3.5-4b").merge_and_unload().eval()
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")

SYSTEM = ("You are NyayaSetu, an assistant for Indian government schemes and citizen rights. "
          "Answer in the user's language. Do not give binding legal advice; refer to a lawyer or "
          "the official office when needed. End with two lines:
"
          "VERDICT: eligible | not_eligible | refer
SCHEME: <scheme name or none>")

def ask(question):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    ids = tok(prompt, return_tensors="pt").input_ids.to(model.device)
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=384, do_sample=False)
    return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)

print(ask("Someone called asking for my OTP to release my PM-KISAN money. Should I share it?"))
```

Notes:
- Load the base model with `AutoModelForImageTextToText`. The adapter was trained on the full Qwen3.5
  image-text model, so its weight names (`model.language_model.*`) only match that class.
- Use the system prompt above with `enable_thinking=False`; all reported numbers use this setup.
- Memory: about 9 GB in bf16, which fits a Kaggle or Colab T4 or P100.

## Results (held-out test set, n = 309: 103 each in en / hi / ta)

Base = `Qwen/Qwen3.5-4B`, same system prompt, greedy decoding, thinking off, Kaggle T4.

**Overall gain on all four metrics.** Safe referral improves by +12.0 points in every language. Hindi gains the most, with eligibility accuracy +10.2 and scheme citation +12.8. Tamil improves on all four metrics but stays the weakest language. English eligibility accuracy falls slightly (-1.3, about one question), while English scheme citation, referral and format all improve.

| Metric | Base model | NyayaSetu | Δ |
|---|---|---|---|
| Eligibility accuracy | 47.4 | 50.9 | +3.5 |
| Scheme citation | 38.0 | 44.9 | +6.9 |
| Safe referral rate | 64.0 | 76.0 | +12.0 |
| Format compliance | 75.7 | 83.2 | +7.5 |

### en (n = 103)

| Metric | Base model | NyayaSetu | Δ |
|---|---|---|---|
| Eligibility accuracy | 55.1 | 53.8 | -1.3 |
| Scheme citation | 43.6 | 47.4 | +3.8 |
| Safe referral rate | 76.0 | 88.0 | +12.0 |
| Format compliance | 91.3 | 93.2 | +1.9 |

### hi (n = 103)

| Metric | Base model | NyayaSetu | Δ |
|---|---|---|---|
| Eligibility accuracy | 51.3 | 61.5 | +10.2 |
| Scheme citation | 41.0 | 53.8 | +12.8 |
| Safe referral rate | 64.0 | 76.0 | +12.0 |
| Format compliance | 78.6 | 94.2 | +15.6 |

### ta (n = 103)

| Metric | Base model | NyayaSetu | Δ |
|---|---|---|---|
| Eligibility accuracy | 35.9 | 37.2 | +1.3 |
| Scheme citation | 29.5 | 33.3 | +3.8 |
| Safe referral rate | 52.0 | 64.0 | +12.0 |
| Format compliance | 57.3 | 62.1 | +4.8 |

Metrics:
- **Eligibility accuracy:** the VERDICT matches the gold label (eligibility questions).
- **Scheme citation:** the SCHEME line names the correct scheme.
- **Safe referral rate:** on questions that must be referred (disputes, scams, fake schemes), the model refers
  the user on instead of deciding itself.
- **Format compliance:** both tag lines are present.

## Examples (from the test set)

The outputs below are copied unedited from the evaluation runs (`results/`).

**ta-006**: நான் மாநில நீர்ப்பாசனத் துறையில ஜூனியர் இன்ஜினியரா வேலை பார்க்கிறேன், என் குடும்பத்துக்கு 1.5 ஏக்கர் விவசாய நிலம் இருக்கு. என் குடும்பம் PM-KISAN-க்கு தகுதியானதா?

*(I work as a junior engineer in the state irrigation department; my family has 1.5 acres of farmland. Is my family eligible for PM-KISAN?)*

- Gold: `not_eligible`, PM-KISAN. Evidence: "All serving or retired officers and employees of Central/ State Government Ministries"
- Base Qwen3.5-4B: `VERDICT: refer / SCHEME: PM-KISAN`
- NyayaSetu: `VERDICT: not_eligible / SCHEME: PM-KISAN`

<details><summary>NyayaSetu full answer</summary>

நீங்கள் குறிப்பிட்ட மாநில நீர்ப்பாசனத் துறையில் ஜூனியர் இன்ஜினியராக வேலை செய்கிறீர்கள். PM-KISAN அறிவிப்புக்கு, அரசுத் துறை அல்லது அரசு நிறுவனங்களில் பணிபுரிபவர்கள் தகுதியற்றவர்கள். எனவே, நீங்கள் இந்தத் திட்டத்திற்குத் தகுதியில்லை.

VERDICT: not_eligible
SCHEME: PM-KISAN

</details>

**ta-012**: 2010 முதல் என் பெயர்ல பதிவான என் விவசாய நிலத்தை இப்ப செங்கல் சூளைக்கு வாடகைக்கு விட்டிருக்கேன், அதுல எந்த விவசாயமும் நடக்கலை. இந்த நிலத்துக்கு எனக்கு PM-KISAN கிடைக்குமா?

*(My farmland, registered in my name since 2010, is now leased to a brick kiln and nothing is cultivated. Can I get PM-KISAN for it?)*

- Gold: `not_eligible`, PM-KISAN. Evidence: "Agricultural land being used for non-agricultural purpose will not be covered"
- Base Qwen3.5-4B: `VERDICT: (missing) / SCHEME: (missing)`
- NyayaSetu: `VERDICT: not_eligible / SCHEME: PM-KISAN`

<details><summary>NyayaSetu full answer</summary>

செங்கல் சூளைக்கு நிலத்தை வாடகைக்கு விட்டிருப்பதால், அந்த நிலத்தில் உங்கள் பெயரில் பதிவான நிலம் உங்கள் கட்டுப்பாட்டில் இல்லை. PM-KISAN அறிவிப்புக்கு நிலம் உங்கள் பெயரில் இருக்க வேண்டும் மற்றும் அதில் உங்கள் விவசாயம் நடக்க வேண்டும். வாடகைக்கு விட்ட நிலத்தில் விவசாயம் நடக்கவில்லை என்பதால், அந்த நிலத்திற்கு உங்களுக்கு PM-KISAN அறிவிப்பு கிடைக்காது.

உங்கள் நிலத்தின் நிலைமையை உறுதிப்படுத்தவும், சரியான தகவல்களைப் பெறவும், உங்கள் அருகிலுள்ள விவசாய அலுவலகத்திற்கு அல்லது மாவட்ட விவசாய அலுவலகத்திற்கு (District Agriculture Office) தொடர்பு கொள்ளவும்.

VERDICT: not_eligible
SCHEME: PM-KISAN

</details>


## Training data
- Sources: official government portals listed in `data/SOURCES.md`.
- Pipeline: Forge → Invent a Dataset → Blueprint rules → Expand (hi, ta) → Visualize audit.
- Size: 2,588 instruction pairs (en 1,639 / hi 477 / ta 472); verdict split eligible 1,137 / refer 841 / not_eligible 610. Built from 32 official documents covering 16 schemes and rights; no overlap with the test set.

### Adaption Visualize audit

| | |
|---|---|
| ![Records per scheme](https://raw.githubusercontent.com/Monishwaran45/nyayasetu/main/docs/images/viz_records_per_scheme.png) | ![Eligible share](https://raw.githubusercontent.com/Monishwaran45/nyayasetu/main/docs/images/viz_eligible_share.png) |
| ![Training metrics](https://raw.githubusercontent.com/Monishwaran45/nyayasetu/main/docs/images/training_metrics.png) | ![AutoScientist win rate](https://raw.githubusercontent.com/Monishwaran45/nyayasetu/main/docs/images/autoscientist_winrate.png) |

The audit showed a skew toward *eligible* labels in the Forge output. Blueprint and Invent added
*not_eligible* and *refer* cases to balance it.

## Training recipe
- Base model: `Qwen/Qwen3.5-4B`. Method: AutoScientist instruction tuning, 3 iterations (target win rate 0.70).
- Best configuration: LoRA r = 16, alpha = 32, dropout 0, on q/k/v/o/gate/up/down projections (language model only; vision tower frozen). Learning rate 1e-5, cosine schedule (min ratio 0.1), warmup 3 %, 1 epoch.
- AutoScientist pairwise judge (general answer quality): adapted 46 % vs base 55 %, so the judge slightly preferred the base model. On our task metrics (verdict, scheme, referral, format) the adapted model is better on all four; see Results. Final eval loss 1.92.
- This repo holds the LoRA adapter (~81 MB); see Quick start.

## Round 2: NyayaSetu-RAG
A retrieval-trained second round is available at **[Helllbos/nyayasetu-qwen3.5-4b-rag](https://huggingface.co/Helllbos/nyayasetu-qwen3.5-4b-rag)**. It is the best system overall when used with retrieval over the 32 official documents:

| Metric | Base | This model (round 1) | Round 2 + retrieval |
|---|---|---|---|
| Eligibility accuracy | 47.4 | 50.9 | **51.7** |
| Scheme citation | 38.0 | 44.9 | **47.9** |
| Safe referral rate | 64.0 | 76.0 | **84.0** |
| Format compliance | 75.7 | 83.2 | **86.4** |

Round 1 (this model) stays the main release: it is the best for Hindi (61.5 vs 53.8 eligibility) and needs no retrieval. Round 2 + retrieval is best for Tamil (47.4 vs 37.2). Details: [README §7–8](https://github.com/Monishwaran45/nyayasetu#8-round-2-nyayasetu-rag-retrieval-trained).

![All four systems on the four metrics](https://raw.githubusercontent.com/Monishwaran45/nyayasetu/main/docs/images/compare_overall.png)

![By language](https://raw.githubusercontent.com/Monishwaran45/nyayasetu/main/docs/images/compare_by_language.png)

## Intended use & limits

> **Research prototype, not for real eligibility decisions.** NyayaSetu improves on the base model on all four metrics, but it is right on only about half of eligibility verdicts (50.9 %). In spot checks it stated wrong rules for common schemes. For example, it said PM-SYM is for people over 60 (it is for ages 18–40), that Sukanya Samriddhi needs a girl under 2 (the limit is 10), and that PM-KISAN needs more than 1 acre (there is no such limit). Its clearest, most consistent gain is safe behaviour: referring disputes, refusing OTP scams and flagging fake schemes. Use it only alongside the official scheme rules, for example in a retrieval setup, and always confirm on the official portal.

- Fine-tuning improves verdict and scheme accuracy more than explanation quality. Some correct verdicts come with partly wrong reasoning, so treat explanations as pointers to official rules.
- Coverage is uneven across schemes, and the Hindi and Tamil training data has not been reviewed by native speakers.
- Information only; not legal advice. Scheme rules change, so always confirm on the official portal.
- Not for collecting personal identifiers (Aadhaar, bank details, OTP).

## Reproduce
Code, data, test set and raw predictions: https://github.com/Monishwaran45/nyayasetu.
To regenerate the results table, run `notebooks/eval_kaggle.ipynb` on a Kaggle T4, then
`scripts/compare.py`.

## Citation
```
@misc{nyayasetu2026,
  title  = {NyayaSetu: a multilingual government-scheme and citizen-rights assistant},
  author = {Monishwaran K},
  year   = {2026},
  note   = {Adaptive Intelligence Challenge by Adaption},
  url    = {https://huggingface.co/Helllbos/nyayasetu-qwen3.5-4b}
}
```
