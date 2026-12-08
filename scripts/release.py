"""Release a model folder to Hugging Face and Kaggle Models.

Usage:
  python scripts/release.py --model-dir out/nyayasetu --hf-repo user/nyayasetu \
      --kaggle-handle user/nyayasetu/transformers/default [--dry-run] [--skip-hf] [--skip-kaggle]

Credentials (never hardcoded):
  Hugging Face: HF_TOKEN environment variable.
  Kaggle: ~/.kaggle/kaggle.json (or KAGGLE_USERNAME / KAGGLE_KEY env vars).
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHT_PATTERNS = ["*.safetensors", "pytorch_model*.bin", "adapter_model.safetensors", "adapter_model.bin"]
TOKENIZER_FILES = ["tokenizer.json", "tokenizer.model", "tokenizer_config.json", "vocab.json"]


def validate(model_dir, card):
    errors, info = [], []
    if not os.path.isdir(model_dir):
        return [f"model dir not found: {model_dir}"], info
    has_config = os.path.isfile(os.path.join(model_dir, "config.json")) or \
        os.path.isfile(os.path.join(model_dir, "adapter_config.json"))
    (info if has_config else errors).append("config.json / adapter_config.json " + ("found" if has_config else "MISSING"))
    weights = sorted({w for p in WEIGHT_PATTERNS for w in glob.glob(os.path.join(model_dir, p))})
    if weights:
        size = sum(os.path.getsize(w) for w in weights) / 1e6
        info.append(f"weights: {len(weights)} file(s), {size:.1f} MB")
    else:
        errors.append("weights MISSING (*.safetensors or pytorch_model*.bin)")
    tok = [t for t in TOKENIZER_FILES if os.path.isfile(os.path.join(model_dir, t))]
    (info if tok else errors).append("tokenizer: " + (", ".join(tok) if tok else "MISSING"))
    if not os.path.isfile(card):
        errors.append(f"model card MISSING: {card}")
    else:
        text = open(card, encoding="utf-8").read()
        info.append(f"model card: {card}")
        if "TODO" in text:
            info.append(f"WARNING: model card still contains {text.count('TODO')} TODO(s)")
    return errors, info


def upload_hf(model_dir, repo, card, private, dry):
    token = os.environ.get("HF_TOKEN")
    print(f"[HF] repo={repo} private={private} token={'set' if token else 'NOT SET'}")
    if dry:
        print(f"[HF] would create repo, upload {model_dir} and {card} as README.md")
        return
    if not token:
        sys.exit("HF_TOKEN env var is required")
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    api.create_repo(repo, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(folder_path=model_dir, repo_id=repo, repo_type="model",
                      ignore_patterns=["README.md", "*.ipynb_checkpoints*"],
                      commit_message="Upload NyayaSetu model")
    api.upload_file(path_or_fileobj=card, path_in_repo="README.md", repo_id=repo,
                    commit_message="Add model card")
    print(f"[HF] done: https://huggingface.co/{repo}")


def upload_kaggle(model_dir, handle, card, license_name, dry):
    # handle = owner/model-slug/framework/variation
    parts = handle.split("/")
    if len(parts) != 4:
        sys.exit("--kaggle-handle must be owner/model-slug/framework/variation")
    owner, slug, framework, variation = parts
    cred = os.path.expanduser("~/.kaggle/kaggle.json")
    has_cred = os.path.isfile(cred) or ("KAGGLE_USERNAME" in os.environ and "KAGGLE_KEY" in os.environ)
    print(f"[Kaggle] handle={handle} credentials={'found' if has_cred else 'NOT FOUND'}")
    model_meta = {"ownerSlug": owner, "slug": slug, "title": slug, "isPrivate": False,
                  "description": open(card, encoding="utf-8").read() if os.path.isfile(card) else "",
                  "publishTime": "", "provenanceSources": ""}
    inst_meta = {"ownerSlug": owner, "modelSlug": slug, "instanceSlug": variation,
                 "framework": framework, "overview": "NyayaSetu fine-tuned weights",
                 "usage": "See model card.", "licenseName": license_name, "fineTunable": True,
                 "trainingData": [], "modelInstanceType": "Unspecified"}
    if dry:
        print("[Kaggle] would run: kaggle models create (if missing) + kaggle models instances create")
        print("[Kaggle] instance metadata:", json.dumps(inst_meta))
        return
    if not has_cred:
        sys.exit("Kaggle credentials not found (~/.kaggle/kaggle.json)")
    with tempfile.TemporaryDirectory() as mdir:
        with open(os.path.join(mdir, "model-metadata.json"), "w", encoding="utf-8") as f:
            json.dump(model_meta, f)
        r = subprocess.run(["kaggle", "models", "create", "-p", mdir], capture_output=True, text=True)
        print("[Kaggle] models create:", (r.stdout + r.stderr).strip() or "ok", "(ignored if it already exists)")
    with tempfile.TemporaryDirectory() as idir:
        for item in os.listdir(model_dir):
            src = os.path.join(model_dir, item)
            (shutil.copytree if os.path.isdir(src) else shutil.copy2)(src, os.path.join(idir, item))
        shutil.copy2(card, os.path.join(idir, "README.md"))
        with open(os.path.join(idir, "model-instance-metadata.json"), "w", encoding="utf-8") as f:
            json.dump(inst_meta, f)
        r = subprocess.run(["kaggle", "models", "instances", "create", "-p", idir], text=True)
        if r.returncode != 0:
            print("[Kaggle] instance exists? pushing a new version instead")
            subprocess.run(["kaggle", "models", "instances", "versions", "create", handle,
                            "-p", idir, "-n", "Update NyayaSetu"], check=True)
    print(f"[Kaggle] done: https://www.kaggle.com/models/{owner}/{slug}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--hf-repo", help="e.g. user/nyayasetu")
    ap.add_argument("--kaggle-handle", help="e.g. user/nyayasetu/transformers/default")
    ap.add_argument("--card", default=os.path.join(ROOT, "MODEL_CARD.md"))
    ap.add_argument("--license", default="Apache 2.0")
    ap.add_argument("--private", action="store_true", help="create HF repo as private")
    ap.add_argument("--skip-hf", action="store_true")
    ap.add_argument("--skip-kaggle", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    errors, info = validate(a.model_dir, a.card)
    for line in info:
        print("  ok  ", line)
    for line in errors:
        print("  FAIL", line)
    if errors:
        sys.exit("Validation failed; nothing uploaded.")
    if not a.skip_hf:
        if not a.hf_repo:
            sys.exit("--hf-repo required (or --skip-hf)")
        upload_hf(a.model_dir, a.hf_repo, a.card, a.private, a.dry_run)
    if not a.skip_kaggle:
        if not a.kaggle_handle:
            sys.exit("--kaggle-handle required (or --skip-kaggle)")
        upload_kaggle(a.model_dir, a.kaggle_handle, a.card, a.license, a.dry_run)
    if a.dry_run:
        print("Dry run complete: validation passed, nothing uploaded.")


if __name__ == "__main__":
    main()
