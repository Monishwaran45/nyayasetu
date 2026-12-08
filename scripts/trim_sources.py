"""Build data/trimmed/: keep only PDF pages relevant to eligibility/benefits/application.
Text pages (.txt) are kept whole. Scores pages by keyword hits; keeps top pages per PDF under a budget."""
import os, re, shutil, sys
from pypdf import PdfReader, PdfWriter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW, OUT = os.path.join(ROOT, "data", "raw"), os.path.join(ROOT, "data", "trimmed")
BUDGET = int(sys.argv[1]) if len(sys.argv) > 1 else 140   # total PDF pages kept
KW = re.compile(r"eligib|beneficiar|exclu|not eligible|criteria|benefit|entitle|document|apply|application|"
                r"income|age|land|install|premium|contribut|loan|amount|faq|grievance|how to|who can|"
                r"पात्र|लाभ|आवेदन", re.I)

shutil.rmtree(OUT, ignore_errors=True)
pages = []  # (score, scheme, file, idx)
for scheme in sorted(os.listdir(RAW)):
    d = os.path.join(RAW, scheme)
    if not os.path.isdir(d):
        continue
    os.makedirs(os.path.join(OUT, scheme), exist_ok=True)
    for f in os.listdir(d):
        p = os.path.join(d, f)
        if f.lower().endswith(".txt"):
            shutil.copy(p, os.path.join(OUT, scheme, f))
        elif f.lower().endswith(".pdf"):
            r = PdfReader(p)
            for i, pg in enumerate(r.pages):
                t = pg.extract_text() or ""
                hits = len(KW.findall(t))
                if len(t) > 200:
                    pages.append((hits / (1 + len(t) / 3000), scheme, f, i))

# guarantee each PDF its best 3 pages, then fill the rest of the budget by score
keep = set()
by_pdf = {}
for s in sorted(pages, reverse=True):
    by_pdf.setdefault((s[1], s[2]), []).append(s)
for lst in by_pdf.values():
    keep.update((x[1], x[2], x[3]) for x in lst[:3])
for s in sorted(pages, reverse=True):
    if len(keep) >= BUDGET:
        break
    if sum(1 for k in keep if k[:2] == (s[1], s[2])) >= 15:
        continue
    keep.add((s[1], s[2], s[3]))

for (scheme, f) in by_pdf:
    idx = sorted(i for (sc, ff, i) in keep if sc == scheme and ff == f)
    if not idx:
        continue
    r, w = PdfReader(os.path.join(RAW, scheme, f)), PdfWriter()
    for i in idx:
        w.add_page(r.pages[i])
    w.write(os.path.join(OUT, scheme, f))
    print(f"{scheme}/{f}: kept {len(idx)}/{len(r.pages)} pages")
print("total PDF pages kept:", len(keep))
