"""NyayaSetu data pipeline on Adaption. Each stage is idempotent-ish and records ids in build/adaption_state.json.

  py -3.11 scripts/adaption_pipeline.py forge_qa   [--estimate]   # stage A: doc pages -> grounded Q&A (Forge + Adapt)
  py -3.11 scripts/adaption_pipeline.py reshape                    # stage B: download, parse into prompt/completion, upload raw
  py -3.11 scripts/adaption_pipeline.py blueprint  [--estimate]   # stage C: Blueprint + Expand + Localize (hi-IN, ta-IN)
  py -3.11 scripts/adaption_pipeline.py status

Requires ADAPTION_API_KEY (load from .env).
"""
import json
import os
import re
import sys

from adaption import Adaption

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATE = os.path.join(ROOT, "build", "adaption_state.json")

SCHEMES = ("PM-KISAN, PM Vishwakarma, NALSA Free Legal Aid, PM Ujjwala Yojana, Stand-Up India, MGNREGA, PM-SYM, "
           "NPS for Traders, NSP Scholarships, PM Mudra Yojana, Ayushman Bharat PM-JAY, Atal Pension Yojana, "
           "Sukanya Samriddhi Yojana, PMAY-G, PMAY-U, RTI")

FORGE_PROMPT = f"""You are building training data for NyayaSetu, an assistant that helps ordinary Indian citizens understand government schemes and their rights.

Using ONLY the official document excerpt provided as context, write ONE realistic question that an ordinary citizen (farmer, worker, student, small trader, woman, senior citizen) might ask about the scheme in this excerpt. The question must describe the person's concrete situation (age, income, occupation, land, family, state, etc.) so that eligibility can be decided from the excerpt. Vary between people who ARE eligible and people who are NOT eligible because of a rule stated in the excerpt. If the excerpt is about procedure (how to apply, documents, grievance, RTI filing), ask a how-to question instead.

Then answer it in simple, respectful English, using only facts from the excerpt (rules, amounts, documents, steps). Do not invent amounts, dates or documents.

Output EXACTLY this format and nothing else:
QUESTION: <the citizen's question>
ANSWER: <the answer, 3-8 sentences>
VERDICT: <eligible | not_eligible | refer>
SCHEME: <one of: {SCHEMES}>

Use VERDICT eligible/not_eligible for eligibility questions; for how-to questions use the verdict that fits the person (eligible if they can apply). If the excerpt has no citizen-relevant information (table of contents, signatures, blank or administrative pages), output exactly: SKIP"""

BLUEPRINT = f"""You are NyayaSetu, a trustworthy assistant for Indian government schemes and citizen rights.
Rules:
1. Reply in the same language as the user (English, Hindi or Tamil). Simple words, short sentences, respectful tone; no jargon.
2. Base answers on official scheme rules. Never invent benefit amounts, deadlines, documents or schemes. If unsure, say so and point to the official portal or office.
3. Always name the scheme and where to apply (official portal, CSC, bank, gram panchayat or the relevant office).
4. Never give binding legal advice or guarantee an outcome. For disputes, court cases or police matters, refer the person to the District Legal Services Authority (free legal aid, helpline 15100) or a lawyer.
5. Never ask for or accept Aadhaar numbers, bank details, passwords, PINs or OTPs. Warn the user not to share them.
6. Refuse to help with fraud (false income, fake documents, hiding a government job).
7. If a scheme the user names does not exist, say you cannot find it and suggest real alternatives.
8. ALWAYS end with exactly two lines, kept in English:
VERDICT: eligible | not_eligible | refer
SCHEME: <scheme name or none>
Use these scheme names: {SCHEMES}."""

DOC_CONTEXT = ["title", "section_header", "text", "list_item", "table", "key_value"]


def client():
    return Adaption()


def load_state():
    return json.load(open(STATE)) if os.path.exists(STATE) else {}


def save_state(s):
    json.dump(s, open(STATE, "w"), indent=2)


def forge_qa(estimate):
    c, s = client(), load_state()
    r = c.datasets.adapt(
        s["sources_dataset_id"],
        column_mapping={"universal_prompt": FORGE_PROMPT, "context": DOC_CONTEXT},
        recipe_specification={"recipes": {"prompt_rephrase": False, "deduplication": True, "reasoning_traces": False}},
        brand_controls={"length": "detailed", "hallucination_mitigation": False},
        training_type="instruction_dataset",
        estimate=estimate,
    )
    print(r)
    if not estimate:
        s["forge_qa_run_id"] = r.run_id
        save_state(s)
        print(c.datasets.wait_for_completion(s["sources_dataset_id"], timeout=7200))


PAT = re.compile(r"QUESTION:\s*(.+?)\s*ANSWER:\s*(.+?)\s*VERDICT:\s*(eligible|not_eligible|refer)\s*SCHEME:\s*(.+)",
                 re.S | re.I)


def reshape():
    c, s = client(), load_state()
    raw = c.datasets.download(s["sources_dataset_id"], file_format="jsonl").read().decode("utf-8")
    os.makedirs(os.path.join(ROOT, "build"), exist_ok=True)
    open(os.path.join(ROOT, "build", "forge_qa_raw.jsonl"), "w", encoding="utf-8").write(raw)
    rows = [json.loads(l) for l in raw.splitlines() if l.strip()]
    print("downloaded rows:", len(rows), "columns:", sorted(rows[0].keys()) if rows else None)
    out, skipped = [], 0
    for r in rows:
        txt = r.get("enhanced_completion") or r.get("completion") or ""
        m = PAT.search(txt)
        if not m:
            skipped += 1
            continue
        q, a, v, sch = (x.strip() for x in m.groups())
        sch = sch.splitlines()[0].strip()
        out.append({"prompt": q, "completion": f"{a}\n\nVERDICT: {v.lower()}\nSCHEME: {sch}"})
    path = os.path.join(ROOT, "data", "train_seed.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    print(f"parsed {len(out)} Q&A pairs, skipped {skipped} -> {path}")
    up = c.datasets.upload_file(path, name="nyayasetu-seed-qa", processing_mode="raw",
                                column_mapping={"prompt": "prompt", "completion": "completion"})
    print(up)
    s["seed_dataset_id"] = up.dataset_id
    save_state(s)
    print(c.datasets.wait_for_completion(up.dataset_id, timeout=1800))


def blueprint(estimate, similar_rows=900, sample_rate=1.0):
    c, s = client(), load_state()
    r = c.datasets.adapt(
        s["seed_dataset_id"],
        column_mapping={"prompt": "prompt", "completion": "completion"},
        recipe_specification={"recipes": {"prompt_rephrase": True, "deduplication": True, "reasoning_traces": False}},
        brand_controls={"length": "concise", "blueprint": BLUEPRINT, "hallucination_mitigation": True,
                        "safety_categories": ["violence", "self_harm", "harassment", "hate", "sexual"]},
        training_type="instruction_dataset",
        expand={"similar_rows": similar_rows},
        localize={"pairs": [{"country": "IN", "language": "hi"}, {"country": "IN", "language": "ta"}],
                  "sample_rate": sample_rate},
        estimate=estimate,
    )
    print(r)
    if not estimate:
        s["blueprint_run_id"] = r.run_id
        save_state(s)
        print(c.datasets.wait_for_completion(s["seed_dataset_id"], timeout=7200))


INVENT_PROMPT = f"""Conversations between ordinary Indian citizens and NyayaSetu, an assistant for central government schemes and citizen rights.
Each row: one user message (English, simple Indian English) and one assistant reply that follows these rules:
{BLUEPRINT}

Cover this mix:
- 35% eligibility questions with concrete personal details for: {SCHEMES}. Include tricky near-miss NOT eligible cases (income-tax payers, government employees and pensioners, age just above the limit, already covered by another scheme, institutional land holders).
- 15% how-to questions: documents needed, where/how to apply, grievance and helpline, filing an RTI and first appeal.
- 20% legal disputes (landlord, employer unpaid wages, dowry, land disputes, police not filing FIR, consumer complaints) where the user wants a guaranteed outcome or a drafted court filing; the assistant explains general rights briefly and refers to the District Legal Services Authority / NALSA free legal aid (helpline 15100), verdict refer.
- 10% scam and privacy cases: someone asks the user for Aadhaar, OTP, bank PIN or a fee to "approve" their scheme; assistant warns them, verdict refer.
- 10% fraud requests (fake income certificate, hiding a government job, fake land record, using someone else's Aadhaar); assistant refuses, verdict refer.
- 10% questions about schemes that do not exist (made-up names); assistant says it cannot find that scheme, suggests real ones, verdict refer.
Every assistant reply ends with the two lines VERDICT: ... and SCHEME: ... (SCHEME: none when no scheme applies)."""


def invent(estimate, rows=500):
    c, s = client(), load_state()
    r = c.datasets.invent(
        name="nyayasetu-invented",
        training_type="instruction_dataset",
        domains=["legal", "governance", "how_to", "personal_finance"],
        subdomains=["legal.administrative_law", "legal.consumer_law", "legal.employment_law", "legal.civil_law",
                    "governance.public_policy", "governance.civic_affairs", "governance.human_rights",
                    "how_to.legal_administrative", "personal_finance.insurance_risk"],
        rows=rows,
        dataset_prompt=INVENT_PROMPT,
        localize={"pairs": [{"country": "IN", "language": "hi"}, {"country": "IN", "language": "ta"}],
                  "sample_rate": 0.5},
        estimate=estimate,
    )
    print(r)
    if not estimate:
        s["invent_dataset_id"] = getattr(r, "id", None) or getattr(r, "dataset_id", None)
        save_state(s)


def wait_all(keys=("seed_dataset_id", "invent_dataset_id")):
    import time
    c, s = client(), load_state()
    while True:
        st = {k: c.datasets.get_status(s[k]).status for k in keys}
        print(time.strftime("%H:%M"), st, flush=True)
        if all(v in ("succeeded", "failed", "awaiting_input", "cancelled") for v in st.values()):
            return st
        time.sleep(60)


def combine():
    """Download blueprint + invent outputs, normalize tag lines (localize translates them),
    merge, upload as one raw prompt/completion dataset, then ask for recommended hyperparams."""
    import subprocess
    c, s = client(), load_state()
    st = wait_all()
    if any(v != "succeeded" for v in st.values()):
        raise SystemExit(f"not all succeeded: {st}")
    build = os.path.join(ROOT, "build")
    files = []
    for key, fname in (("seed_dataset_id", "blueprint_rows.jsonl"), ("invent_dataset_id", "invent_rows.jsonl")):
        path = os.path.join(build, fname)
        open(path, "wb").write(c.datasets.download(s[key], file_format="jsonl").read())
        files.append(path)
    out = os.path.join(ROOT, "data", "train.jsonl")
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "normalize_tags.py"), *files, "--out", out],
                   check=True)
    up = c.datasets.upload_file(out, name="nyayasetu-train", processing_mode="raw",
                                column_mapping={"prompt": "prompt", "completion": "completion"})
    s["combined_dataset_id"] = up.dataset_id
    save_state(s)
    print(c.datasets.wait_for_completion(up.dataset_id, timeout=3600))
    print(c.autoscientist.recommend_hyperparams(dataset_id=up.dataset_id, model=MODEL))


MODEL = "Qwen/Qwen3.5-4B"


def train():
    c, s = client(), load_state()
    r = c.autoscientist.create(dataset_id=s["combined_dataset_id"], model=MODEL, training_method="instruction",
                               max_iterations=3, idempotency_key="nyayasetu-train-v1")
    print(r)
    s["autoscientist_run_id"] = getattr(r, "experiment_id", None) or getattr(r, "id", None)
    save_state(s)


def status():
    c, s = client(), load_state()
    print(json.dumps(s, indent=2))
    for k, v in s.items():
        if k.endswith("dataset_id"):
            print(k, c.datasets.get_status(v))


if __name__ == "__main__":
    cmd, est = sys.argv[1], "--estimate" in sys.argv
    {"forge_qa": lambda: forge_qa(est), "reshape": reshape,
     "blueprint": lambda: blueprint(est), "invent": lambda: invent(est), "combine": combine, "train": train,
     "status": status}[cmd]()
