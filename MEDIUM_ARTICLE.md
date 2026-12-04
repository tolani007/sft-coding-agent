# How I Trained My Own AI Coding Agent From Real Work Logs

Most large language models can write a short Python function when you give them a clean prompt. However, real software work does not look like a one-line quiz. Real coding requires an agent loop: read the project files, run a test command, read the error message, fix the broken line, and run the test again until it passes.

I wanted to teach an open model how to work inside that loop. Starting from `google/gemma-2-9b-it`, I trained my own coding agent and named it `eigentiki`. Along the way, I hit a classic agent training bug that pushed my loss up to `4.5201` and taught my model to stay silent. Fixing that bug dropped my held-out evaluation loss almost ten times lower, down to **`0.4379`**, while keeping **100 percent** of the base model's Python coding score on HumanEval (`107 / 164`).

In this article, I share the full pipeline I built, the exact mistake that broke my first run, and how **completion-only loss masking** made the whole system work.

## 1. Why Training an Agent Is Different From Standard Fine-Tuning

A standard chatbot takes one user question and writes one text answer. A coding agent works in a repeating four-step cycle:

1. **Think:** Plan the next step inside `<think>...</think>` tags.
2. **Act:** Call a tool (`bash`, `read`, `write`, or `edit`) by writing valid JSON inside `<tool_call>...</tool_call>` tags, then stop and wait.
3. **Observe:** Read the computer's reply inside `<tool_response>...</tool_response>` tags.
4. **Repeat:** Keep thinking and acting across many turns until the task is done.

Base models often fail at this cycle. They forget the JSON tool format after a few turns, stop too early when a command fails, or invent fake terminal outputs instead of waiting for the computer to run the command.

To teach this cycle, I used **Supervised Fine-Tuning (SFT)** on real coding agent sessions. Think of SFT like an apprentice watching a skilled builder at work: the model reads thousands of real multi-turn sessions and learns how to plan, call tools, and fix mistakes.

## 2. Building and Cleaning a 6,238-Session Dataset

Good agent behavior comes from clean, real-world traces. I combined five trace sources into one unified dataset and published it at [focustiki/sft-coding-agent-traces](https://huggingface.co/datasets/focustiki/sft-coding-agent-traces):

* **5,035** Pi coding agent sessions (`vojtavlas2/pi-agent-traces-sft`) with `<think>` steps and `bash`, `read`, `write`, and `edit` calls.
* **883** coding chat examples (`sergiopaniego/pi-mono-chat`).
* **220** of my own local coding agent sessions, scrubbed with regex filters so private API keys, emails, and file usernames were replaced with `[REDACTED]`.
* **99** raw Pi-Mono event streams (`badlogicgames/pi-mono`), converted from raw JSON events into multi-turn chat.
* **1** long reference session from Ben Burtenshaw (`burtenshaw/sft-on-traces`).

### Two Data Rules That Mattered Most

First, **I kept sessions where commands failed and the agent fixed them.** Clean, error-free runs look nice, yet error-recovery runs teach the most useful skill: reading a traceback and trying a better fix.

Second, **I removed 2,414 empty assistant turns.** In my first pass, I did not notice that 2,414 cut-off turns in the public traces had blank text (`""`) and zero tool calls. When I tested my first model in Google Colab, the cell ran for 52 seconds and printed nothing at all. Those blank rows had taught my model that silence was a valid answer. Deleting every empty assistant turn, adding missing system prompts, and trimming long sessions at clean assistant stops gave me **6,238 spotless examples** (**5,614** for training and **624** held out for testing).

## 3. The Core Lesson: Completion-Only Loss Masking

If you remember only one idea from this article, make it this one: **never train an agent to predict tool outputs.**

In standard fine-tuning, a model tries to predict every single word in a document. Look at what happens if you do that on a coding session:

```text
WRONG (Standard Training):
[System Prompt] -> [User Task] -> [Agent Think + Tool Call] -> [3,000 Words of Bash Output]
   TRAINED           TRAINED              TRAINED                       TRAINED (BAD!)
```

A model cannot guess the exact timestamps, file sizes, or compiler logs that a computer will print back. Forcing the model to guess random terminal text creates noisy updates and teaches the model to write fake `<tool_response>` blocks on its own.

The fix is **completion-only loss masking**. In PyTorch, any token given the label `-100` produces zero loss and zero gradient update:

```text
RIGHT (Completion-Only Loss Masking):
[System Prompt] -> [User Task] -> [Agent Think + Tool Call + Stop] -> [Tool Output] -> [Next Agent Step]
  MASKED (-100)    MASKED (-100)           TRAINED (LEARN!)            MASKED (-100)    TRAINED (LEARN!)
```

### How My First Mask Broke (v1 vs v2)

In my first training sweep (v1), I used a helper function that waited for `<|im_start|>assistant\n` to turn training on, and waited for `<|im_start|>user\n` to turn masking (`-100`) back on.

When I audited my v1 results, my best evaluation loss was stuck at a very high **`4.5201`**. Careful inspection showed two hidden bugs:

1. **Tool outputs leaked into training:** The default ChatML template turned all 30,883 `tool` messages into `<|im_start|>system` blocks instead of `user` blocks. Because the masker only watched for `<|im_start|>user`, it never turned masking back on after an assistant tool call. All 30,883 tool outputs stayed unmasked!
2. **Newline merges skipped assistant turns:** Whenever an assistant turn started with a blank line before `<tool_call>`, Gemma's tokenizer merged `\n` + `\n` into a single `\n\n` token. The text-search masker missed the header and skipped 6,219 assistant turns completely.

To make masking 100 percent exact in v2, I stopped using string search after tokenization. Instead, I built `input_ids` and `labels` **turn by turn** directly from the structured message list:

```python
for msg in messages:
    role = msg["role"]
    content = (msg.get("content") or "").strip()

    if role == "system":
        ids = tokenizer.encode(f"<|im_start|>system\n{content}<|im_end|>\n", add_special_tokens=False)
        input_ids.extend(ids)
        labels.extend([-100] * len(ids))

    elif role == "user":
        ids = tokenizer.encode(f"<|im_start|>user\n{content}<|im_end|>\n", add_special_tokens=False)
        input_ids.extend(ids)
        labels.extend([-100] * len(ids))

    elif role == "tool":
        ids = tokenizer.encode(
            f"<|im_start|>user\n<tool_response>\n{content}\n</tool_response><|im_end|>\n",
            add_special_tokens=False,
        )
        input_ids.extend(ids)
        labels.extend([-100] * len(ids))

    elif role == "assistant":
        body = build_assistant_body(msg)
        body_ids = tokenizer.encode(f"{body}<|im_end|>", add_special_tokens=False)
        input_ids.extend(asst_header_ids + body_ids + nl_ids)
        labels.extend(([-100] * len(asst_header_ids)) + body_ids + ([-100] * len(nl_ids)))
```

Before starting the GPU sweep, I added an automated `assert` check on a real multi-turn trace to verify that zero `<tool_response>`, `system`, or `user` tokens appeared in the trained labels, and that `<|im_end|>` stop tokens were included so the agent knows when to pause and wait.

## 4. Running a Fair 3-Run QLoRA Sweep

Full fine-tuning of a 9-billion-parameter model takes huge GPU memory. Using **4-bit QLoRA** and **Unsloth**, I froze the base `google/gemma-2-9b-it` weights in 4-bit precision and trained lightweight LoRA adapter matrices across all attention and MLP layers.

Instead of guessing one set of numbers, I followed Ben Burtenshaw's sweep method:
1. Vary **learning rate**, **LoRA rank**, and **sequence length**.
2. Fix the selection rule **before** seeing any results: **lowest evaluation loss on the 624 held-out test sessions wins**.
3. Log every run live to Weights and Biases on a 95 GB NVIDIA RTX PRO 6000 Blackwell GPU in Google Colab.

### Final Sweep Results (v2 Clean Mask)

| Run Name | Learning Rate | LoRA Rank | Sequence Length | Eval Loss | Train Loss |
|---|---|---|---|---|---|
| `run_1` | `0.0002` | `16` | `4096` | `0.5167` | `0.5658` |
| **`run_2` (Winner)** | **`0.0001`** | **`32`** | **`8192`** | **`0.4379`** | **`0.4849`** |
| `run_3` | `0.00005` | `64` | `8192` | `0.4417` | `0.4885` |

Look at what happened once the mask bug was fixed:

* **Loss dropped almost 10x:** Best evaluation loss fell from `4.5201` (v1) all the way down to **`0.4379`** (v2).
* **The winner flipped from 4,096 tokens to 8,192 tokens:** In my broken v1 run, `run_1` (`4096` tokens) had beaten `run_2` (`8192` tokens) only because longer sequences contained more unmasked random bash text. With clean `-100` masking in v2, **`run_2` (`8192` tokens, rank `32`) won clearly (`0.4379` vs `0.5167`)**. Coding sessions are long, so giving the agent 8,192 tokens of context helped it make much better decisions on later turns.

## 5. Evaluating `eigentiki` Against the Base Model

After pushing the winning `run_2` adapter to [focustiki/eigentiki](https://huggingface.co/focustiki/eigentiki), I ran all **164** official HumanEval Python unit tests (`greedy` decoding) and 5 `<tool_call>` JSON checks on both the 4-bit base model and `eigentiki`.

| Metric | Base Model (`gemma-2-9b-it-bnb-4bit`) | Trained Agent (`focustiki/eigentiki`) |
|---|---|---|
| **HumanEval `pass@1` (164 unit tests)** | **`65.24%` (`107 / 164`)** | **`65.24%` (`107 / 164`)** |
| **Skill Retention vs Base Model** | Baseline | **`100%` (`0.0%` drop)** |
| **Tool `<tool_call>` Tag Rate** | `100%` (`5 / 5`) | `100%` (`5 / 5`) |
| **Valid Tool JSON Rate** | `100%` (`5 / 5`) | `100%` (`5 / 5`) |

### Honest Review: Why Did HumanEval Tie at 65.24 Percent?

At first glance, you might wonder why SFT did not push HumanEval higher than `65.24%`. Published research explains why this tie is actually the expected result for Stage 1 SFT:

1. **Task mismatch (`SWE-Gym`, Pan et al.):** HumanEval tests writing a standalone function in one turn with zero files and zero tools. Google already heavily tuned `gemma-2-9b-it` on standalone code puzzles. My 6,238 training sessions taught multi-turn repository work (`bash`, `read`, `write`, `edit`), not standalone puzzles. For agent SFT, HumanEval serves as a **non-regression sanity check** to verify that teaching a new tool format did not damage the model's core Python skill.
2. **SFT locks in format; RL raises pass rates (`SFT Memorizes, RL Generalizes`, Chu et al., 2025):** SFT teaches stable `<think>` reasoning and `<tool_call>` structure without forgetting (`0.0%` drop here), which is required before Reinforcement Learning can optimize unit-test pass rates.
3. **Limits of current tests:** A 1-turn format check and single-turn HumanEval do not measure multi-turn error recovery across real repositories. Running full multi-turn repository benchmarks (such as SWE-bench tasks inside Docker sandboxes with Inspect AI) is the proper way to measure multi-turn gains directly.

## 6. Five Practical Lessons From This Project

1. **Test your token mask before you train:** Write a 10-line `assert` check that decodes your unmasked labels on one sample. If you see system prompts or tool outputs in that text, stop and fix your masker before spending GPU hours.
2. **Audit your dataset for blank turns:** Cut-off sessions with empty assistant messages quietly train your model to output nothing.
3. **Keep one tool contract everywhere:** Make sure your data script, training chat template, and inference script all use the exact same tool names (`bash`, `read`, `write`, `edit`) and tag format.
4. **Match your GPU memory to your sequence length:** On a 22 GB L4 GPU, `batch_size=4` and `eval_batch_size=8` at 4,096 to 8,192 tokens caused slow memory swapping (`0.01` steps per second). Moving to a 95 GB GPU let all three 8,192-token sweep runs finish cleanly in one session.
5. **Fix your winner rule upfront:** Picking `lowest eval_loss` before training starts keeps your sweep honest and repeatable.

## 7. What Comes Next: Climbing the Agent Training Ladder

Supervised Fine-Tuning is **Stage 1** of the four-stage agent post-training ladder:

1. **Stage 1: SFT on Expert Traces (Completed here):** Teaches the model the agent contract (`<think>` -> `<tool_call>` -> `<tool_response>` -> repeat) with completion-only loss masking.
2. **Stage 2: On-Policy Distillation:** Compresses reasoning traces from larger teacher models while reducing multi-turn drift.
3. **Stage 3: Reinforcement Learning with Verifiable Rewards (GRPO):** Uses `focustiki/eigentiki` as the starting policy, generates multiple candidate fixes, runs real unit tests, and rewards solutions that pass. This is the stage that pushes `pass@1` above the base model.
4. **Stage 4: Environment RL:** Trains the agent inside live Docker sandboxes on full multi-file codebases.

Now that `eigentiki` has a clean Stage 1 foundation (`0.4379` held-out loss and zero coding regression), Stage 3 GRPO training with unit-test rewards is my next step.

## 8. Open-Source Links and References

Everything from this project is public so you can inspect, test, or build on it:

* **Trained Model (`eigentiki`):** https://huggingface.co/focustiki/eigentiki
* **Cleaned SFT Dataset (6,238 traces):** https://huggingface.co/datasets/focustiki/sft-coding-agent-traces
* **GitHub Repository (Notebooks and Scripts):** https://github.com/tolani007/sft-coding-agent
* **References:**
  * Ben Burtenshaw, *Training Agents* series and `burtenshaw/training-agents`
  * Mario Zechner (`badlogicgames`), *Pi coding agent* and `pi-mono` dataset
  * Pan et al., *Training Software Engineering Agents and Verifiers with SWE-Gym* (arXiv:2412.21139)
  * Chu et al., *SFT Memorizes, RL Generalizes: A Comparative Study of Foundation Model Post-training* (arXiv:2501.17161)
