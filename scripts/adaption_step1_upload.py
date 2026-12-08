"""Step 1: zip data/raw (documents only), upload to Adaption, and get a FREE credit quote.
Spends no credits: preprocessing is NOT launched here."""
import json, os, sys, time, zipfile
from adaption import Adaption

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", sys.argv[1] if len(sys.argv) > 1 else "raw")
ZIP = os.path.join(ROOT, "build", "nyayasetu_sources.zip")
STATE = os.path.join(ROOT, "build", "adaption_state.json")

with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
    for d, _, files in os.walk(RAW):
        for f in files:
            if f == "manifest.csv":
                continue
            p = os.path.join(d, f)
            z.write(p, os.path.relpath(p, RAW))
print("zip:", ZIP, round(os.path.getsize(ZIP) / 1e6, 1), "MB")

c = Adaption()
up = c.datasets.upload_file(ZIP, name="nyayasetu-sources")
print("upload:", up)
ds_id = getattr(up, "dataset_id", None) or getattr(up, "id", None)
json.dump({"sources_dataset_id": ds_id}, open(STATE, "w"), indent=2)

for _ in range(40):
    q = c.datasets.get_preprocessing_credits(ds_id)
    print("quote:", q)
    if getattr(q, "is_final", None) or getattr(q, "isFinal", None):
        break
    time.sleep(15)
