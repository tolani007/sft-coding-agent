# SFT Coding Agent: eigentiki

I trained a large language model to work as a coding agent. I named it `eigentiki`. I used Supervised Fine-Tuning (SFT) with 4-bit QLoRA and Unsloth.

## What This Project Does

I started from the base model `google/gemma-2-9b-it`. I taught it how to think step by step inside `<think>` tags, call coding tools (`bash`, `read`, `write`, `edit`) inside `<tool_call>` JSON blocks, and fix errors across multiple turns. I trained it on **6,238** clean coding sessions (**5,614** train and **624** test).

The core rule in this project is **completion-only loss masking**:
* I set the training mask to `-100` on 100 percent of system prompts, user prompts, and `<tool_response>` outputs.
* The model learns **only** from assistant thinking, tool calls, answers, and `<|im_end|>` stop tokens.
* It never tries to guess random file text or terminal logs from the outside world.

## Project Links

* **Model on Hugging Face:** [focustiki/eigentiki](https://huggingface.co/focustiki/eigentiki)
* **Dataset on Hugging Face:** [focustiki/sft-coding-agent-traces](https://huggingface.co/datasets/focustiki/sft-coding-agent-traces)
* **Training Sweep Notebook:** [notebooks/sft_training.ipynb](notebooks/sft_training.ipynb)
* **Benchmark Notebook:** [notebooks/eval_agent.ipynb](notebooks/eval_agent.ipynb)
* **Agent Test Notebook:** [notebooks/inference.ipynb](notebooks/inference.ipynb)
* **Evaluation Guide:** [EVALUATION_GUIDE.md](EVALUATION_GUIDE.md)

## How I Trained and Selected the Model

I did not guess which settings work best. Before training started, I fixed one clear rule: **the run with the lowest evaluation loss on held-out test data wins**. I ran a 3-run sweep on a 95 GB NVIDIA RTX PRO 6000 Blackwell GPU in Google Colab and tracked every run live in Weights and Biases.

### Final Sweep Results (v2 Clean Mask)

| Run Name | Learning Rate | LoRA Rank | Sequence Length | Eval Loss | Train Loss |
|---|---|---|---|---|---|
| `run_1` | `0.0002` | `16` | `4096` | `0.5167` | `0.5658` |
| **`run_2` (Winner)** | **`0.0001`** | **`32`** | **`8192`** | **`0.4379`** | **`0.4849`** |
| `run_3` | `0.00005` | `64` | `8192` | `0.4417` | `0.4885` |

`run_2` won with the lowest evaluation loss (**`0.4379`**). I uploaded this winning adapter, its custom ChatML tool template, and `sweep_log.json` to Hugging Face.

### Key Lesson From Fixing Loss Masking

In my first draft (v1), a ChatML role mismatch left tool outputs unmasked and blank lines caused token merges. That bug kept evaluation loss high (`4.5201`) and made 8,192-token runs score worse than 4,096-token runs because longer sequences contained more random terminal text.

After I cleaned 2,414 empty turns from the data and built exact turn-by-turn `-100` masking (v2), evaluation loss dropped from `4.5201` down to **`0.4379`**, and longer context (`8192` tokens in `run_2`) clearly beat `4096` tokens (`0.5167`).

## Unit Test Sanity Check

Right after the sweep, I tested the winning `run_2` model on the first 10 official HumanEval Python problems with real unit tests. It passed **`10/10` unit tests** (`100 percent`). For the full 164-problem HumanEval test and tool format check, use [notebooks/eval_agent.ipynb](notebooks/eval_agent.ipynb) or [scripts/evaluate_agent.py](scripts/evaluate_agent.py).

## Folder Structure

* `notebooks/`: Google Colab notebooks for the 3-run training sweep, the 164-problem evaluation, and quick agent testing.
* `scripts/`: Python scripts to download traces, remove private keys, merge and clean data, push to Hugging Face, and run Inspect AI tests.
* `configs/`: Default project settings (`configs/default.yaml`).
* `hf_space_files/`: Docker setup files to run Inspect AI and Inspect View on a GPU Space.
