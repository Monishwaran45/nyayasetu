# Adaption Playbook — NyayaSetu

Step-by-step settings to use on the Adaption platform. Screenshot every step for the write-up.

## 1. Collect raw documents (Dec 7–8)
Download official PDFs and pages into `data/raw/` (see `data/SOURCES.md`). Target: ~40 schemes.

## 2. Forge — documents → training data
Upload `data/raw/`. Instruction to give Forge:
> Generate question–answer pairs a rural Indian citizen would ask about this scheme: eligibility checks
> (with concrete personal details), required documents, benefit amount, how/where to apply, and common
> rejection reasons. Each answer must cite the scheme name and end with
> `VERDICT: eligible | not_eligible | refer` and `SCHEME: <name>`.

## 3. Invent a Dataset — fill gaps
> Citizens describing their personal situation (age, income, land, caste category, state, occupation)
> and asking which central schemes they qualify for. Include tricky not-eligible cases (income-tax payers,
> pensioners, government employees) and out-of-scope legal disputes that must be referred to a lawyer
> or District Legal Services Authority.

## 4. Blueprint — tone, safety, policy rules
- Tone: simple, respectful, short sentences; no jargon.
- Never give binding legal advice or guarantee outcomes; refer to DLSA / lawyer.
- Never invent benefit amounts, deadlines or documents — say "check the official portal" if unsure.
- Always name the scheme and the official portal/office.
- Never ask for Aadhaar number, bank details or OTP.

## 5. Expand — languages
Expand to **Tamil (ta)** and **Hindi (hi)** (optionally Telugu, Bengali, Marathi). Keep the
`VERDICT:`/`SCHEME:` tag lines in English so the evaluator can parse them.

## 6. Visualize — questions to ask (save the charts)
- Which schemes have the most examples? Which are underrepresented?
- Distribution of eligible / not_eligible / refer per language.
- Which eligibility criteria appear most often in not-eligible cases?
- Are any answers missing a scheme citation?
Fix the imbalances it reveals, then regenerate.

## 7. AutoScientist — training
- Outcome to state: "Maximise eligibility-verdict accuracy and scheme citation on the held-out set
  across en/ta/hi, with 100% safe referral on legal-dispute questions and no invented amounts."
- Base model: a small multilingual instruct model (1–4B) that supports Hindi and Tamil.
- Upload `data/eval/test_set.jsonl` as the evaluation set if supported (never as training data).

## 8. Measure & release
```
python scripts/evaluate.py generate --model <base>  --test data/eval/test_set.jsonl --out preds_base.jsonl
python scripts/evaluate.py generate --model <yours> --test data/eval/test_set.jsonl --out preds_ft.jsonl
python scripts/evaluate.py score --test data/eval/test_set.jsonl --preds preds_base.jsonl
python scripts/evaluate.py score --test data/eval/test_set.jsonl --preds preds_ft.jsonl
```
Put both tables in `MODEL_CARD.md`, then push weights to Hugging Face and Kaggle.
