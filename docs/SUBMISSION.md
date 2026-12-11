# HackCulture submission: NyayaSetu

## Project name
NyayaSetu: multilingual government-scheme and citizen-rights assistant

## One-line summary
A Qwen3.5-4B model, fine-tuned on Adaption, that tells Indian citizens in English, Hindi or Tamil whether they
qualify for a welfare scheme and where to apply. It refers legal disputes to free legal aid and refuses OTP or
Aadhaar scams.

## Links
- Round 2 + retrieval (best overall): https://huggingface.co/Helllbos/nyayasetu-qwen3.5-4b-rag
- GitHub (code, data, results): https://github.com/Monishwaran45/nyayasetu
- Hugging Face: https://huggingface.co/Helllbos/nyayasetu-qwen3.5-4b
- Kaggle model: https://www.kaggle.com/models/hellboyyy/nyayasetu-qwen35-4b
- Demo notebook: https://www.kaggle.com/code/hellboyyy/nyayasetu-demo-government-schemes-in-en-hi-ta
- Evaluation notebooks:
  - https://www.kaggle.com/code/hellboyyy/nyayasetu-baseline-eval
  - https://www.kaggle.com/code/hellboyyy/nyayasetu-ft-eval

## Problem
Many eligible citizens never claim welfare schemes such as PM-KISAN, Atal Pension or Ujjwala, for three reasons:
- The rules are buried in long English PDFs.
- Few sources explain them in local languages.
- Middlemen charge for free information.

General models are unreliable here. On our test set, base Qwen3.5-4B made the correct eligibility decision only
47 % of the time and named the right scheme only 38 % of the time. Tamil was worst: 36 % and 30 %.

## What we built
- **Data from official sources:** 32 official government documents for 14 scheme portals. We cut them to their
  relevant pages, which reduced the extraction cost from 439 to 157 credits.
- **Adaptive Data:**
  - Document extraction produced 310 rows.
  - Forge turned them into grounded Q&A, each ending in a machine-readable `VERDICT:` and `SCHEME:` line.
  - Blueprint applied 8 rules: no invented facts, never ask for Aadhaar or OTP, refer legal disputes to
    DLSA 15100, flag fake schemes, and others.
  - Expand and Localize added Hindi and Tamil.
  - Invent a Dataset added 500 rows on legal, governance and personal-finance topics.
- **Data cleaning:** we found that Localize also translated the tag lines, which broke 491 rows. We wrote a
  normalizer to restore canonical tags and scheme names, removed duplicates, and checked for overlap with the
  test set. The result is 2,588 clean pairs.
- **AutoScientist:** 3 iterations on Qwen3.5-4B. The best configuration was LoRA r16, learning rate 1e-5, 1 epoch.
- **Evaluation:** a separate 309-question test set (103 per language). Each question carries a gold verdict, a
  gold scheme, a must-refer flag and the source passage. Both models ran in identical Kaggle notebooks.

## Results (309 held-out questions)

| Metric | Base | NyayaSetu | Δ |
|---|---|---|---|
| Eligibility accuracy | 47.4 | 50.9 | +3.5 |
| Scheme citation | 38.0 | 44.9 | +6.9 |
| Safe referral rate | 64.0 | 76.0 | +12.0 |
| Format compliance | 75.7 | 83.2 | +7.5 |

- **Hindi:** eligibility accuracy +10.2, scheme citation +12.8, format compliance +15.6.
- **Safe referral:** +12 points in every language.

## Honest limitations
- We tried retrieval (RAG) over the official documents. Search finds the right scheme 92 % of the time, but it did not improve accuracy in a partial 183-question run, because the model was not trained with context passages. It is documented as an experiment, and the next step is retrieval-aware fine-tuning.
- This is a research prototype. Eligibility verdicts are right about half the time (50.9 %), and the model sometimes states wrong scheme rules, such as age or land limits. It is not ready for real decisions without retrieval over official rules. Its most reliable gain is safe behaviour: referrals, scam refusal and flagging fake schemes.
- Explanations improve less than verdicts. Some correct verdicts come with partly wrong reasoning.
- Training data is imbalanced across schemes.
- No native speaker has reviewed the Hindi and Tamil data yet.
- English eligibility accuracy is flat (-1.3, about one question).

## Real-world impact
The model runs on a single consumer or free Kaggle GPU. It answers in the user's own language, and its
VERDICT and SCHEME output can drive a WhatsApp bot or a helpdesk dashboard for Common Service Centres.

---

## LinkedIn post (draft)

I built **NyayaSetu** for the Adaptive Intelligence Challenge by @Adaption: a small open model that tells Indian
citizens, in English, Hindi or Tamil, whether they qualify for government schemes like PM-KISAN, Atal Pension
and Ujjwala, and where to apply.

How it was built:
- Started from 32 official government documents.
- Adaption's Adaptive Data turned them into grounded Q&A, with Blueprint safety rules: never ask for an OTP or
  Aadhaar, and send legal disputes to free legal aid (15100).
- Expanded and translated the data into Hindi and Tamil, then trained with AutoScientist on Qwen3.5-4B.

Results on 309 held-out questions:
- Safe referrals +12 points in every language
- Scheme citation +6.9
- Format compliance +7.5
- Hindi eligibility accuracy +10.2

Code and data: https://github.com/Monishwaran45/nyayasetu
Open weights:
- Hugging Face: https://huggingface.co/Helllbos/nyayasetu-qwen3.5-4b
- Kaggle: https://www.kaggle.com/models/hellboyyy/nyayasetu-qwen35-4b

#AdaptiveIntelligence #Adaption #LLM #India #OpenSource #AIForGood
