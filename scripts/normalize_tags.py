"""Normalize the final VERDICT/SCHEME tag lines of Adaption-generated rows.

Localize/translate also translated the two tag lines (e.g. "निर्णय: पात्र", "முடிவு: தகுதியற்றவர்").
The model must always emit them in English, so map them back:
  VERDICT: eligible | not_eligible | refer
  SCHEME: <canonical English scheme name | none>

Usage: py -3.11 scripts/normalize_tags.py <in.jsonl> [<in2.jsonl> ...] --out data/train.jsonl
Input rows: Adaption downloads (enhanced_prompt / enhanced_completion) or {prompt, completion}.
Prompts that are JSON chat turns ({"role":"user","content":...}) are unwrapped.
"""
import json
import re
import sys
from collections import Counter

NOT_ELIG = re.compile(r"not[_ ]eligible|पात्र नहीं|अपात्र|தகுதியற்ற|தகுதியில்லை|தகுதி இல்லை", re.I)
REFER = re.compile(r"\brefer|referral|संदर्भ|रेफर|குறிப்ப", re.I)
ELIG = re.compile(r"\beligible|पात्र|தகுதியுடைய|தகுதியுள்ள", re.I)
VERDICT_KEY = re.compile(r"^\s*\**\s*(verdict|निर्णय|निष्कर्ष|முடிவு|t?தீர்ப்பு|tீர்ப்பு)\s*\**\s*:", re.I)
SCHEME_KEY = re.compile(r"^\s*\**\s*(scheme|योजनाएं|योजना|t?திட்டம்|tிட்டம்)\s*\**\s*:", re.I)

# (pattern, canonical) — first match wins; order matters (specific before generic)
SCHEMES = [
    (r"none|कोई नहीं|லாகு|இல்லை|எதுவும்|लागू नहीं", "none"),
    (r"kisan|किसान|கிசான்", "PM-KISAN"),
    (r"vishwakarma|विश्वकर्मा|விஸ்வகர்மா", "PM Vishwakarma"),
    (r"nalsa|legal aid|विधिक|कानूनी सहायता|சட்ட உதவி|சட்ட சேவை", "NALSA Free Legal Aid"),
    (r"ujjwala|उज्ज्वला|உஜ்வாலா|உஜ்ஜ்வாலா", "PM Ujjwala Yojana"),
    (r"stand-?up|स्टैंड|ஸ்டாண்ட்", "Stand-Up India"),
    (r"mgnrega|mgnregs|nrega|मनरेगा|रोजगार गारंटी|ஊரக வேலை|நூறு நாள்", "MGNREGA"),
    (r"nps.{0,10}trader|व्यापारी|வர்த்தக", "NPS for Traders"),
    (r"pm-?sym|shram yogi|श्रम योगी|ஷ்ரம் யோகி|மான்தன்|मानधन", "PM-SYM"),
    (r"scholar|nsp|छात्रवृत्ति|உதவித்தொகை", "NSP Scholarships"),
    (r"mudra|मुद्रा|முத்ரா", "PM Mudra Yojana"),
    (r"pm-?jay|ayushman|आयुष्मान|ஆயுஷ்மான்", "Ayushman Bharat PM-JAY"),
    (r"atal|अटल|அடல்", "Atal Pension Yojana"),
    (r"sukanya|सुकन्या|சுகன்யா", "Sukanya Samriddhi Yojana"),
    (r"pmay-?u|urban|शहरी|நகர்ப்புற", "PMAY-U"),
    (r"pmay|awas|आवास|ஆவாஸ்|வீட்டு வசதி", "PMAY-G"),
    (r"\brti\b|सूचना का अधिकार|தகவல் அறியும்", "RTI"),
]


def verdict_of(s):
    if NOT_ELIG.search(s):
        return "not_eligible"
    if REFER.search(s):
        return "refer"
    if ELIG.search(s):
        return "eligible"
    return None


def scheme_of(s):
    for pat, name in SCHEMES:
        if re.search(pat, s, re.I):
            return name
    return "none"


def unwrap(p):
    p = (p or "").strip()
    if p.startswith("{"):
        try:
            return json.loads(p).get("content", p)
        except Exception:
            pass
    if p.startswith("["):
        try:
            turns = json.loads(p)
            return " ".join(t["content"] for t in turns if t.get("role") == "user")
        except Exception:
            pass
    return p


def normalize(prompt, completion):
    lines = (completion or "").rstrip().splitlines()
    verdict = scheme = None
    body_end = len(lines)
    # scan the last ~6 lines for tag lines
    for i in range(len(lines) - 1, max(-1, len(lines) - 7), -1):
        l = lines[i].strip()
        if not l:
            continue
        if SCHEME_KEY.match(l) and scheme is None:
            scheme = scheme_of(l.split(":", 1)[1])
            body_end = i
        elif VERDICT_KEY.match(l) and verdict is None:
            verdict = verdict_of(l.split(":", 1)[1])
            body_end = i
    if verdict is None:
        return None
    body = "\n".join(lines[:body_end]).rstrip()
    return {"prompt": unwrap(prompt), "completion": f"{body}\n\nVERDICT: {verdict}\nSCHEME: {scheme or 'none'}"}


def main():
    args = sys.argv[1:]
    out = args[args.index("--out") + 1]
    ins = [a for a in args[: args.index("--out")]]
    rows, dropped, seen = [], 0, set()
    for path in ins:
        for l in open(path, encoding="utf-8"):
            if not l.strip():
                continue
            r = json.loads(l)
            p = r.get("enhanced_prompt") or r.get("prompt")
            c = r.get("enhanced_completion") or r.get("completion")
            n = normalize(p, c)
            if n is None or not n["prompt"] or n["prompt"] in seen:
                dropped += 1
                continue
            seen.add(n["prompt"])
            rows.append(n)
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    v = Counter(re.search(r"VERDICT: (\w+)", r["completion"]).group(1) for r in rows)
    s = Counter(re.search(r"SCHEME: (.+)", r["completion"]).group(1) for r in rows)
    print(f"kept {len(rows)}, dropped {dropped} -> {out}")
    print("verdicts:", dict(v))
    print("schemes:", s.most_common())


if __name__ == "__main__":
    main()
