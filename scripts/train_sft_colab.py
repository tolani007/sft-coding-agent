#!/usr/bin/env python3
"""
Colab CLI helper script for SFT training on google/gemma-2-9b-it.
Note: For the full 3-run sweep with Unsloth, use notebooks/sft_training.ipynb.
"""

import subprocess
import sys


def main():
    cmd = [sys.executable, "scripts/train_sft.py"] + sys.argv[1:]
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
