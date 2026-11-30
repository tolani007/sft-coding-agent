#!/usr/bin/env python3
"""
push_dataset.py
Push local cleaned JSONL splits and dataset card to Hugging Face Hub.
"""

import os
from pathlib import Path
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
env_path = ROOT / ".env"
if env_path.exists():
    for line in env_path.read_text().splitlines():
        if line.startswith("HF_TOKEN="):
            os.environ.setdefault("HF_TOKEN", line.split("=", 1)[1].strip())

HF_TOKEN = os.environ.get("HF_TOKEN")
if not HF_TOKEN:
    raise RuntimeError("Set HF_TOKEN in your environment or .env file")

REPO_NAME = "focustiki/sft-coding-agent-traces"

print("=" * 60)
print(f"PUSHING CLEAN DATASET TO HUGGING FACE: {REPO_NAME}")
print("=" * 60)

dataset = load_dataset(
    "json",
    data_files={
        "train": str(ROOT / "data" / "train.jsonl"),
        "test": str(ROOT / "data" / "eval.jsonl"),
    },
)

print(f"Loaded clean splits: train={len(dataset['train'])}, test={len(dataset['test'])}")
dataset.push_to_hub(REPO_NAME, token=HF_TOKEN, private=False)

# Merge auto-generated dataset_info YAML with our human-readable HF_README.md body
api = HfApi(token=HF_TOKEN)
hub_readme_path = hf_hub_download(REPO_NAME, "README.md", repo_type="dataset", token=HF_TOKEN)
hub_readme = Path(hub_readme_path).read_text()

local_readme = (ROOT / "HF_README.md").read_text()
# Strip frontmatter from local_readme
if local_readme.startswith("---"):
    parts = local_readme.split("---", 2)
    body = parts[2].strip() if len(parts) == 3 else local_readme
else:
    body = local_readme.strip()

# Keep hub_readme's dataset_info frontmatter if present
if hub_readme.startswith("---"):
    hparts = hub_readme.split("---", 2)
    frontmatter = "---" + hparts[1] + "---\n\n"
else:
    frontmatter = ""

merged_readme = frontmatter + body + "\n"
api.upload_file(
    path_or_fileobj=merged_readme.encode(),
    path_in_repo="README.md",
    repo_id=REPO_NAME,
    repo_type="dataset",
)

print(f"Clean dataset and README pushed to https://huggingface.co/datasets/{REPO_NAME}")
