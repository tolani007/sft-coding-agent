#!/bin/bash
set -e
echo "Starting Inspect AI evaluation on focustiki/eigentiki..."
inspect eval evaluate_agent.py --model hf/focustiki/eigentiki --limit 10
echo "Evaluation finished. Starting Inspect View web server..."
inspect view --port 7860 --host 0.0.0.0
