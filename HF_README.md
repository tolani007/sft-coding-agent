---
license: mit
task_categories:
- text-generation
language:
- en
tags:
- code
- agent
- tool-use
size_categories:
- 1K<n<10K
---

# My AI Coding Helper Data

I use this data to train `eigentiki`, my coding agent. I use Supervised Fine-Tuning with completion-only loss masking.

## What is in this data

This clean dataset has 6,238 examples (5,614 train and 624 test):
* 5,035 Pi coding agent sessions with `<think>` steps and `bash`, `read`, `write`, and `edit` tool calls.
* 883 clean coding chat examples.
* 220 of my own coding agent sessions with private secrets removed.
* 99 raw Pi-Mono sessions converted to multi-turn chat format.
* 1 Codex reference session from Ben Burtenshaw.

## Cleaning rules I applied

* I removed all 2,414 empty assistant turns so the model never learns to stay silent.
* Every example starts with a clear system prompt and ends with a real assistant action or answer.
* Every example starts its first assistant turn inside a 4,096 token window so no rows are lost to truncation.
