#!/usr/bin/env python3
"""
push_dataset.py
Push local cleaned JSONL splits (as Parquet) and dataset card to Hugging Face Hub.
"""

import os
import tempfile
from pathlib import Path
from datasets import load_dataset
from huggingface_hub import CommitOperationAdd, HfApi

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

with tempfile.TemporaryDirectory() as tmpdir:
    train_pq = os.path.join(tmpdir, "train-00000-of-00001.parquet")
    test_pq = os.path.join(tmpdir, "test-00000-of-00001.parquet")
    dataset["train"].to_parquet(train_pq)
    dataset["test"].to_parquet(test_pq)

    readme_bytes = (ROOT / "HF_README.md").read_bytes()

    api = HfApi(token=HF_TOKEN)
    api.create_commit(
        repo_id=REPO_NAME,
        repo_type="dataset",
        commit_message="Upload cleaned 6,238 SFT coding agent traces",
        operations=[
            CommitOperationAdd(path_in_repo="data/train-00000-of-00001.parquet", path_or_fileobj=train_pq),
            CommitOperationAdd(path_in_repo="data/test-00000-of-00001.parquet", path_or_fileobj=test_pq),
            CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=readme_bytes),
        ],
    )

print(f"Clean dataset and README pushed to https://huggingface.co/datasets/{REPO_NAME}")
