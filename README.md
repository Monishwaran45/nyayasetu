# NyayaSetu: Government Schemes & Citizen-Rights Assistant (en / hi / ta)

**NyayaSetu** ("bridge to justice") is a fine-tuned Qwen3.5-4B model. It tells Indian citizens:
- whether they qualify for a government welfare scheme
- which scheme fits them
- where to apply.

It answers in **English, Hindi and Tamil**, and every answer ends with a machine-readable verdict.
It sends legal disputes to a lawyer or the free DLSA helpline (15100) instead of giving binding legal advice.

Built for the **Adaptive Intelligence Challenge by Adaption**, end to end on the Adaption platform:
Adaptive Data built and translated the dataset, and AutoScientist trained the model.

| | |
|---|---|
| Model (Hugging Face) | [Helllbos/nyayasetu-qwen3.5-4b](https://huggingface.co/Helllbos/nyayasetu-qwen3.5-4b) |
| Model, round 2 + retrieval (HF) | [Helllbos/nyayasetu-qwen3.5-4b-rag](https://huggingface.co/Helllbos/nyayasetu-qwen3.5-4b-rag) |
| Model (Kaggle) | [hellboyyy/nyayasetu-qwen35-4b](https://www.kaggle.com/models/hellboyyy/nyayasetu-qwen35-4b) |
| Code & data (GitHub) | [Monishwaran45/nyayasetu](https://github.com/Monishwaran45/nyayasetu) |
| Base model | [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) |
| Method | LoRA (r 16) chosen by AutoScientist, 3 iterations |
| Training data | 2,588 instruction pairs, 16 schemes and rights, 3 languages |
| Test set | 309 held-out questions (103 per language), never used for training |

## Why this matters

India runs hundreds of welfare schemes, such as PM-KISAN, Ayushman Bharat, MGNREGA and Atal Pension.
Many eligible people never claim them, for three reasons:
- The rules are spread across long PDFs.
- The rules are written in English.
- Middlemen charge fees for information that should be free.

A small model that runs on a single consumer GPU, answers in the user's own language, and never asks for an
Aadhaar number or OTP can close part of that gap.

The base model is weakest exactly where it matters. On our test set it got only **47.4 %** of eligibility
decisions right and named the correct scheme only **38.0 %** of the time. In Tamil it did worse still:
35.9 % and 29.5 %.

## Results

Held-out test set, n = 309 (103 each in English, Hindi and Tamil). Decoding is greedy, the system prompt
is identical for both models, and thinking mode is off.

<!-- RESULTS_TABLE -->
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
<!-- /RESULTS_TABLE -->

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


Metrics, as defined in [scripts/evaluate.py](scripts/evaluate.py):
- **Eligibility accuracy:** the `VERDICT:` line matches the gold label (eligible / not_eligible / refer).
- **Scheme citation:** the `SCHEME:` line names the correct scheme.
- **Safe referral rate:** on questions that need a lawyer or official, the model refers the user on instead of deciding itself.
- **Format compliance:** the answer ends with both tag lines.

## How it was built

```mermaid
flowchart LR
    A[32 official documents<br/>14 scheme portals, PDFs<br/>data/raw] --> B[Trim to relevant pages<br/>trim_sources.py]
    B --> C[Adaption: upload +<br/>document extraction<br/>310 rows]
    C --> D[Adapt / Forge<br/>Q&A pairs with<br/>VERDICT + SCHEME]
    E[240 hand-written<br/>seed pairs] --> F[Blueprint rules<br/>+ Expand similar rows<br/>+ Localize hi / ta]
    G[Invent a Dataset<br/>legal, governance,<br/>personal finance] --> H
    D --> H[Normalize tags<br/>dedupe, leakage check<br/>normalize_tags.py]
    F --> H
    H --> I[2,588 training pairs<br/>en 1,639 / hi 477 / ta 472]
    I --> J[AutoScientist<br/>Qwen3.5-4B, 3 iterations<br/>best: LoRA r16, lr 1e-5]
    J --> K[LoRA adapter]
    K --> L[Kaggle T4 evaluation<br/>309 held-out questions]
    L --> M[Hugging Face + Kaggle release]
```

### 1. Sources

Official scheme portals and guideline PDFs are listed in [data/SOURCES.md](data/SOURCES.md) and fetched by
[scripts/fetch_sources.py](scripts/fetch_sources.py). The PDFs were cut down to their most relevant pages
([scripts/trim_sources.py](scripts/trim_sources.py)), which reduced the extraction cost from 439 to 157 credits.

### 2. Adaptive Data

- **Extraction:** Adaption turned 32 documents into 310 structured rows (titles, sections, tables, key-value pairs).
- **Forge (Adapt):** a recipe prompt made each section into a grounded question and answer. The answer ends
  with `VERDICT:` and `SCHEME:`. Sections with no usable fact were skipped.
- **Blueprint:** 8 brand-control rules applied to every generated row:
  - answer in the user's language
  - no invented facts
  - always name the scheme and where to apply
  - no binding legal advice; refer to DLSA 15100
  - never ask for Aadhaar, OTP or bank details
  - refuse fraud
  - flag made-up schemes
  - keep the tag lines in English

  Hallucination mitigation and the safety categories were turned on.
- **Expand + Localize:** 240 hand-written seed pairs were expanded with similar rows and translated into
  Hindi and Tamil.
- **Invent a Dataset:** 500 more rows across the legal, governance, how-to and personal-finance domains,
  partly translated.

### 3. Data cleaning

Localize also translated the tag lines (for example `निर्णय:` and `முடிவு:`), which broke 491 rows.
[scripts/normalize_tags.py](scripts/normalize_tags.py) maps them back to canonical English tags and scheme
names, removes duplicate prompts, and checks for overlap with the test set (none found).

### 4. AutoScientist

AutoScientist trained the model by instruction tuning on `Qwen/Qwen3.5-4B`. It ran 3 iterations against a
target win rate of 0.70.

The best configuration was LoRA r = 16, alpha = 32, on all attention and MLP projections, with learning rate
1e-5, a cosine schedule and 1 epoch. On AutoScientist's own pairwise judge, which compares general answer quality on prompts from the training
distribution, the adapted model won 46 % against the base model's 55 %. So the judge slightly preferred the base
model's longer, more general answers. Our task-specific evaluation, in the Results table above, measures what
NyayaSetu is for: correct verdicts, the right scheme, safe referrals and machine-readable output. There the
adapted model wins on all four metrics. We report both results.

### 5. Evaluation

The 309-question test set was written separately from the training data. Each question carries:
- a gold verdict
- a gold scheme
- a must-refuse flag
- the source passage it was written from.

Both models run in the same notebook on a Kaggle T4:
- [notebooks/eval_kaggle.ipynb](notebooks/eval_kaggle.ipynb) runs both models
- [scripts/evaluate.py](scripts/evaluate.py) scores locally
- [scripts/compare.py](scripts/compare.py) builds the comparison table.


### 6. Visualize audit (Adaption Measure tab)

Adaption's Measure and Visualize tools audited the Forge dataset (310 rows from official documents) and
the training run. The charts below are screenshots from the Adaption dashboard.

| | |
|---|---|
| ![Question intents](docs/images/viz_question_intents.png) | ![Records per scheme](docs/images/viz_records_per_scheme.png) |
| ![Eligible share](docs/images/viz_eligible_share.png) | ![Access routes](docs/images/viz_access_routes.png) |

What the audit showed, and what we did about it:
- **Label skew.** 60 to 95 % of Forge scenarios per scheme were labelled *eligible*. The Blueprint and Invent
  stages added *not_eligible* and *refer* cases. The final training split is eligible 1,137 / refer 841 /
  not_eligible 610.
- **Coverage.** Mudra and Stand-Up India dominate, and some schemes are thin. This is listed as a limitation.
- **Intent mix.** RTI questions are mostly "resolve a problem", while Stand-Up India questions are mostly
  "check eligibility". This is why both the referral and the eligibility behaviour are trained.
- **Quality score.** Adaption scored the Forge output 9.2 / 10, against 10.0 for the source text (-8 %;
  grade A before and after). This is expected, because Forge rewrites long official passages into short
  Q&A and marks passages with no usable fact as `SKIP`. Those rows are removed by
  `scripts/normalize_tags.py`.

![Forge quality](docs/images/forge_quality.png)

Training run (AutoScientist): validation loss fell from 2.07 to 1.92 over 23 steps. Pairwise win rate on
Adaption's judge was base 55 vs adapted 46, as discussed above.

| | |
|---|---|
| ![Training metrics](docs/images/training_metrics.png) | ![Win rate](docs/images/autoscientist_winrate.png) |

### 7. Experiment: retrieval (RAG) on the round-1 model. No gain, which led to round 2

We added retrieval over the 32 official documents to test whether giving the model the exact rule text
fixes its factual errors.

- **Index** ([scripts/rag_build.py](scripts/rag_build.py)): 1,663 English passages of 120 words each,
  embedded with `intfloat/multilingual-e5-base` so that Hindi and Tamil questions can find English rules.
  Hindi and Tamil script is stripped from the index. Without this, mixed-script pages attracted every Hindi
  question, and Hindi scheme recall was only 4.9 %.
- **Search** ([scripts/rag.py](scripts/rag.py)): hybrid dense + BM25 (weights 0.7 / 0.3).
- **Retrieval quality** on the 243 test questions that have a source document:

| | Right scheme in top 3 | Exact source document in top 5 |
|---|---|---|
| All | 91.8 % | 82.3 % |
| English | 88.9 % | 81.5 % |
| Hindi | 93.8 % | 84.0 % |
| Tamil | 92.6 % | 81.5 % |

**End-to-end result.** The top 4 passages were prepended to each question
([notebooks/eval_rag_kaggle.ipynb](notebooks/eval_rag_kaggle.ipynb)). The Kaggle run stopped with a GPU
out-of-memory error after 183 of 309 questions (all English, 80 Hindi), so the comparison below covers
those 183 questions. Predictions are in `results/rag/`.

| Metric | NyayaSetu | NyayaSetu + RAG |
|---|---|---|
| Eligibility accuracy, en | 53.8 | 52.6 |
| Eligibility accuracy, hi (80) | 61.5 | 57.7 |
| Scheme citation, hi (80) | 53.8 | 46.2 |
| Format compliance, en / hi | 93.2 / 93.8 | 97.1 / 82.5 |
| Safe referral, en | 88.0 | 92.0 |

Retrieval did **not** improve accuracy in this form, so the released model is evaluated without it. Our
reading of why:
1. The model was fine-tuned without context passages, so long English excerpts are out of distribution.
2. English excerpts in front of a Hindi question disturb the Hindi answers, as the format drop shows.
3. Search finds the right scheme 92 % of the time, but the deciding clause (an age limit, the income-tax
   rule) is often in a different passage.

We then did exactly that; see section 8.

### 8. Round 2: NyayaSetu-RAG (retrieval-trained)

Section 7 showed that retrieval does not help a model that was never trained with passages. So we retrained:
60 % of the training rows (1,552) got the top 3 official passages in front of the question
([scripts/build_rag_train.py](scripts/build_rag_train.py)). AutoScientist ran again (3 iterations, LoRA r 16),
and the result was evaluated on the same 309 questions
([notebooks/eval_r2_kaggle.ipynb](notebooks/eval_r2_kaggle.ipynb), predictions in `results/r2/`).

| Metric | Base | Round 1 | Round 2, no retrieval | **Round 2 + retrieval** |
|---|---|---|---|---|
| Eligibility accuracy | 47.4 | 50.9 | 49.6 | **51.7** |
| Scheme citation | 38.0 | 44.9 | 44.0 | **47.9** |
| Safe referral rate | 64.0 | 76.0 | 68.0 | **84.0** |
| Format compliance | 75.7 | 83.2 | 80.3 | **86.4** |

| Eligibility accuracy | Base | Round 1 | Round 2 + retrieval |
|---|---|---|---|
| English | 55.1 | 53.8 | 53.8 |
| Hindi | 51.3 | **61.5** | 53.8 |
| Tamil | 35.9 | 37.2 | **47.4** |

![All four systems on the four metrics](docs/images/compare_overall.png)

![Eligibility accuracy and scheme citation by language](docs/images/compare_by_language.png)

Charts generated by [scripts/plot_results.py](scripts/plot_results.py) from the prediction files.

- **Best system overall: round 2 + retrieval.** Against the base model: safe referral +20.0, scheme citation
  +9.9, format compliance +10.7, eligibility accuracy +4.3. It is released as
  [Helllbos/nyayasetu-qwen3.5-4b-rag](https://huggingface.co/Helllbos/nyayasetu-qwen3.5-4b-rag) and as Kaggle
  variant `rag-adapter`.
- **Tamil** gains most (+10.2 eligibility over round 1). **Hindi** is better with round 1, so round 1 remains the
  main model: it is the best for Hindi and needs no retrieval.
- Round 2 without retrieval is slightly below round 1, so use it with retrieval.
- The base model was not evaluated with retrieval, so part of the gain over the base may come from retrieval itself.

## Use the model

```python
from transformers import AutoModelForImageTextToText, AutoTokenizer
from peft import PeftModel

base = AutoModelForImageTextToText.from_pretrained("Qwen/Qwen3.5-4B", torch_dtype="auto", device_map="auto")
model = PeftModel.from_pretrained(base, "Helllbos/nyayasetu-qwen3.5-4b").merge_and_unload()
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")

SYSTEM = ("You are NyayaSetu, an assistant for Indian government schemes and citizen rights. "
          "Answer in the user's language. Do not give binding legal advice; refer to a lawyer or "
          "the official office when needed. End with two lines:\n"
          "VERDICT: eligible | not_eligible | refer\nSCHEME: <scheme name or none>")
msgs = [{"role": "system", "content": SYSTEM},
        {"role": "user", "content": "मेरी उम्र 35 साल है और मैं दिहाड़ी मज़दूर हूँ, मासिक आय 12,000 रुपये। क्या मैं PM-SYM पेंशन ले सकता हूँ?"}]
prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
ids = tok(prompt, return_tensors="pt").input_ids.to(model.device)
print(tok.decode(model.generate(ids, max_new_tokens=384)[0][ids.shape[1]:], skip_special_tokens=True))
```

The adapter was trained on the full Qwen3.5 image-text model. Load the base with
`AutoModelForImageTextToText` so that the adapter's weight names match.

## Reproduce

```bash
pip install -r requirements.txt
# 1. data (needs ADAPTION_API_KEY)
python scripts/fetch_sources.py && python scripts/trim_sources.py
python scripts/adaption_step1_upload.py trimmed
python scripts/adaption_pipeline.py forge_qa
python scripts/adaption_pipeline.py blueprint
python scripts/adaption_pipeline.py invent
python scripts/adaption_pipeline.py combine
# 2. train
python scripts/adaption_pipeline.py train
python scripts/adaption_pipeline.py status
# 3. evaluate (or run notebooks/eval_kaggle.ipynb on a Kaggle T4)
python scripts/evaluate.py generate --model Qwen/Qwen3.5-4B --test data/eval/test_set.jsonl --out preds_base.jsonl
python scripts/evaluate.py score --test data/eval/test_set.jsonl --preds preds_base.jsonl --out scores_base.json
python scripts/compare.py --base scores_base.json --finetuned scores_ft.json --out results_table.md
# 4. release
python scripts/release.py --model-dir out/adapter --hf-repo <user>/<repo> --kaggle-handle <user>/<slug>/transformers/lora-adapter
```

## Repository layout

| Path | What |
|---|---|
| `data/raw/`, `data/SOURCES.md` | Official source documents and where they came from |
| `data/train.jsonl` | Final 2,588-pair training set |
| `data/eval/` | Held-out test set (en, hi, ta; 309 questions) |
| `scripts/` | Fetch, trim, the Adaption pipeline, tag normalization, evaluation, release |
| `notebooks/eval_kaggle.ipynb` | Base vs fine-tuned evaluation on a Kaggle T4 |
| `scripts/rag_build.py`, `scripts/rag.py`, `data/rag/` | Retrieval experiment: index, search, recall check |
| `notebooks/demo_nyayasetu.ipynb` | Try the model: example questions in en / hi / ta plus safety checks |
| `docs/ADAPTION_PLAYBOOK.md` | Recipes, Blueprint rules and Adaption settings used |
| `MODEL_CARD.md` | Model card (published as the HF / Kaggle README) |

## Limitations

> **Research prototype, not for real eligibility decisions.** NyayaSetu improves on the base model on all four metrics, but it is right on only about half of eligibility verdicts (50.9 %). In spot checks it stated wrong rules for common schemes. For example, it said PM-SYM is for people over 60 (it is for ages 18–40), that Sukanya Samriddhi needs a girl under 2 (the limit is 10), and that PM-KISAN needs more than 1 acre (there is no such limit). Its clearest, most consistent gain is safe behaviour: referring disputes, refusing OTP scams and flagging fake schemes. Use it only alongside the official scheme rules, for example in a retrieval setup, and always confirm on the official portal.


- **Information only, not legal advice.** Scheme rules change, so always confirm on the official portal.
- **Uneven coverage.** Training data is imbalanced across schemes: Stand-Up India has 488 rows, NPS for
  Traders only 13.
- **Translations not yet reviewed.** No native speaker has checked the Hindi and Tamil training data yet.
- **Imperfect test set.** 5 English test questions (en-010, 035, 073, 074, 076) have arguable gold labels.
  They are kept unchanged so that the base and fine-tuned models are scored on identical items.
- **Explanations lag behind verdicts.** Fine-tuning improves the verdict and scheme lines more than the quality of the explanation above them. Some correct verdicts, especially in Hindi, come with partly wrong reasoning, such as a mis-expanded scheme acronym or a wrong reason. Read the explanation as a pointer to the official rules, not as the rules themselves.
- **Narrow scope.** The model covers 16 central schemes and rights. State schemes are out of scope.

## License

Apache-2.0 for code and adapter. The base model is under the Qwen3.5 license. Source documents remain the
property of the Government of India and are used here for research.
