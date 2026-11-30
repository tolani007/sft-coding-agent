#!/usr/bin/env python3
"""
merge_all_data.py
Combine all raw trace sources into clean train.jsonl and eval.jsonl splits.

Key fixes in this version:
1. Uses one consistent Pi tool schema (bash, read, write, edit) and system prompt.
2. Fixes Pi-Mono raw trace parsing (thinking blocks, toolCall blocks, toolResult roles).
3. Reads Burtenshaw's raw example.jsonl directly instead of reading data/train.jsonl.
4. Removes all empty assistant turns (no text and no tool calls) that taught silent outputs.
5. Trims cut-off trailing non-assistant turns and filters overly long prompts so every
   example has real assistant tokens within a 4096 token window.
"""

import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path

# Allow importing preprocess.py from the same folder
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from preprocess import events_to_chat  # noqa: E402

PI_SYSTEM_PROMPT = """You are eigentiki, an expert coding agent. You solve software tasks by reading files, running commands, editing code, and writing files.

Available tools:
- bash: Execute shell commands. Arguments: {"command": "<shell command>"}
- read: Read file contents. Arguments: {"path": "<file path>"}
- write: Create or overwrite a file. Arguments: {"path": "<file path>", "content": "<file content>"}
- edit: Replace exact text in a file. Arguments: {"path": "<file path>", "oldText": "<exact text>", "newText": "<replacement>"}

Before acting, reason step by step inside <think>...</think> tags. To call one or more tools, output a JSON list inside <tool_call>...</tool_call> tags. Wait for each <tool_response> before continuing."""

CHAT_SYSTEM_PROMPT = (
    "You are eigentiki, an expert coding assistant. "
    "Answer coding questions clearly and accurately."
)

SECRET_PATTERNS = [
    re.compile(r"hf_[a-zA-Z0-9]{20,}"),
    re.compile(r"sk-[a-zA-Z0-9\-]{20,}"),
    re.compile(r"ghp_[a-zA-Z0-9]{36}"),
    re.compile(r"wandb_v1_[a-zA-Z0-9_]{20,}"),
]


def redact(text: str) -> str:
    for pattern in SECRET_PATTERNS:
        text = pattern.sub("[REDACTED]", text)
    return text


def extract_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") not in ("thinking", "toolCall", "tool_use"):
                val = block.get("text", "") or block.get("content", "")
                if isinstance(val, str) and val:
                    parts.append(val)
        return "\n".join(parts)
    return ""


def normalize_tool_calls(tool_calls) -> list[dict]:
    if not isinstance(tool_calls, list):
        return []
    cleaned = []
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function")
        if isinstance(fn, dict):
            name = fn.get("name", "")
            args = fn.get("arguments", "{}")
        else:
            name = tc.get("name", "")
            args = tc.get("arguments", tc.get("input", "{}"))
        if not name:
            continue
        if not isinstance(args, str):
            args = json.dumps(args)
        cleaned.append(
            {
                "id": str(tc.get("id", "")),
                "type": "function",
                "function": {"name": str(name), "arguments": args},
            }
        )
    return cleaned


def trim_to_max_tokens(messages: list[dict], max_tokens: int) -> list[dict]:
    """Keep turns from the start up to max_tokens, ending on an assistant turn."""
    kept: list[dict] = []
    running_chars = 0
    char_limit = max_tokens * 4
    for m in messages:
        m_chars = len(m.get("content", "") or "") + len(json.dumps(m.get("tool_calls", [])))
        if running_chars + m_chars > char_limit and any(x["role"] == "assistant" for x in kept):
            break
        kept.append(m)
        running_chars += m_chars
    while kept and kept[-1]["role"] != "assistant":
        kept.pop()
    return kept


def clean_messages(
    raw_messages: list[dict],
    default_system_prompt: str,
    max_tokens: int = 24000,
    max_prompt_chars_before_first_assistant: int = 10000,
) -> list[dict] | None:
    """Clean a message list and return None if the conversation is invalid."""
    cleaned: list[dict] = []

    for m in raw_messages:
        if not isinstance(m, dict):
            continue
        role = m.get("role", "")
        content = redact((m.get("content") or "").strip())

        if role == "system":
            if content and not cleaned:
                cleaned.append({"role": "system", "content": content})

        elif role == "user":
            if not content:
                continue
            if cleaned and cleaned[-1]["role"] == "user":
                cleaned[-1]["content"] += "\n\n" + content
            else:
                cleaned.append({"role": "user", "content": content})

        elif role == "assistant":
            tcs = normalize_tool_calls(m.get("tool_calls"))
            # Drop silent empty assistant turns that have neither text nor tool calls
            if not content and not tcs:
                continue
            # Reject rare synthetic rows that hallucinate special control tags inside assistant output
            combined_asst = content + json.dumps(tcs)
            if any(tag in combined_asst for tag in ("<|im_start|>", "<|im_end|>", "<tool_response>")):
                return None
            msg_out: dict = {"role": "assistant", "content": content}
            if tcs:
                msg_out["tool_calls"] = tcs
            cleaned.append(msg_out)

        elif role in ("tool", "toolResult"):
            tool_text = content if content else "(no output)"
            msg_out = {
                "role": "tool",
                "tool_call_id": str(m.get("tool_call_id", "")),
                "content": tool_text,
            }
            cleaned.append(msg_out)

    # Prepend default system prompt if missing
    if not cleaned or cleaned[0]["role"] != "system":
        cleaned.insert(0, {"role": "system", "content": default_system_prompt})

    # Trim long multi-hour sessions to max_tokens at an assistant boundary instead of dropping them
    cleaned = trim_to_max_tokens(cleaned, max_tokens)

    # Must contain at least system + user + assistant
    has_user = any(m["role"] == "user" for m in cleaned)
    has_assistant = any(m["role"] == "assistant" for m in cleaned)
    if not (has_user and has_assistant) or len(cleaned) < 3:
        return None

    # Ensure the first assistant turn begins well inside a 4096-token sequence window
    chars_before_asst = 0
    for m in cleaned:
        if m["role"] == "assistant":
            break
        chars_before_asst += len(m.get("content", ""))
    if chars_before_asst > max_prompt_chars_before_first_assistant:
        return None

    if estimate_tokens(cleaned) > max_tokens:
        return None

    return cleaned


def example_hash(ex: dict) -> str:
    msgs = ex.get("messages", [])
    # Skip index 0 (system prompt) when hashing so identical user/assistant sessions deduplicate
    body = [m for m in msgs if m.get("role") != "system"]
    key = "|".join(
        m.get("role", "")
        + ":"
        + (m.get("content", "") or "")[:200]
        + ":"
        + json.dumps(m.get("tool_calls", []))[:200]
        for m in body[:5]
    )
    return hashlib.md5(key.encode()).hexdigest()


def estimate_tokens(messages: list[dict]) -> int:
    total = sum(
        len(m.get("content", "") or "") + len(json.dumps(m.get("tool_calls", [])))
        for m in messages
    )
    return total // 4


def load_vojtavlas2(path: str, max_tokens: int = 24000) -> list[dict]:
    examples = []
    skipped = 0
    with open(path) as f:
        for line in f:
            obj = json.loads(line)
            msgs = clean_messages(obj.get("messages", []), PI_SYSTEM_PROMPT)
            if msgs is None or estimate_tokens(msgs) > max_tokens:
                skipped += 1
                continue
            examples.append({"messages": msgs, "source": "vojtavlas2"})
    print(f"  vojtavlas2: {len(examples)} loaded, {skipped} skipped")
    return examples


def convert_pi_mono_session(events: list[dict]) -> list[dict] | None:
    raw_messages: list[dict] = [{"role": "system", "content": PI_SYSTEM_PROMPT}]

    for event in events:
        if event.get("type") != "message":
            continue
        msg = event.get("message", {})
        if not isinstance(msg, dict):
            continue
        role = msg.get("role", "")

        if role == "user":
            content = redact(extract_text(msg.get("content", "")).strip())
            if content:
                raw_messages.append({"role": "user", "content": content})

        elif role == "assistant":
            tool_calls = []
            text_parts = []
            raw_content = msg.get("content", [])
            if isinstance(raw_content, str) and raw_content.strip():
                text_parts.append(raw_content.strip())
            elif isinstance(raw_content, list):
                for block in raw_content:
                    if not isinstance(block, dict):
                        continue
                    btype = block.get("type")
                    if btype == "thinking":
                        t = (block.get("thinking", "") or block.get("text", "")).strip()
                        if t:
                            text_parts.append(f"<think>\n{t}\n</think>")
                    elif btype == "text":
                        t = (block.get("text", "") or "").strip()
                        if t:
                            text_parts.append(t)
                    elif btype in ("toolCall", "tool_use"):
                        args = block.get("arguments") if "arguments" in block else block.get("input", {})
                        tool_calls.append(
                            {
                                "id": block.get("id", ""),
                                "type": "function",
                                "function": {
                                    "name": block.get("name", ""),
                                    "arguments": args if isinstance(args, str) else json.dumps(args),
                                },
                            }
                        )
            joined = redact("\n\n".join(text_parts).strip())
            if joined or tool_calls:
                entry: dict = {"role": "assistant", "content": joined}
                if tool_calls:
                    entry["tool_calls"] = tool_calls
                raw_messages.append(entry)

        elif role in ("tool", "toolResult"):
            tool_call_id = msg.get("toolCallId", "") or msg.get("tool_use_id", "") or event.get("id", "")
            content = redact(extract_text(msg.get("content", "")).strip())
            raw_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": str(tool_call_id),
                    "content": content if content else "(no output)",
                }
            )

    return clean_messages(raw_messages, PI_SYSTEM_PROMPT)


def load_pi_mono(directory: str, max_tokens: int = 24000) -> list[dict]:
    examples = []
    skipped = 0
    pi_dir = Path(directory)
    if not pi_dir.exists():
        print(f"  pi-mono: directory not found at {directory}")
        return []

    files = sorted(pi_dir.glob("*.jsonl"))
    for fpath in files:
        events = []
        with open(fpath) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        events.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
        msgs = convert_pi_mono_session(events)
        if msgs is None or estimate_tokens(msgs) > max_tokens:
            skipped += 1
            continue
        examples.append({"messages": msgs, "source": "pi-mono"})

    print(f"  pi-mono: {len(examples)} loaded from {len(files)} files, {skipped} skipped")
    return examples


def load_pi_mono_chat(path: str, max_tokens: int = 24000) -> list[dict]:
    examples = []
    skipped = 0
    with open(path) as f:
        for line in f:
            obj = json.loads(line)
            msgs = clean_messages(obj.get("messages", []), CHAT_SYSTEM_PROMPT)
            if msgs is None or estimate_tokens(msgs) > max_tokens:
                skipped += 1
                continue
            examples.append({"messages": msgs, "source": "pi-mono-chat"})
    print(f"  pi-mono-chat: {len(examples)} loaded, {skipped} skipped")
    return examples


def load_burtenshaw(raw_path: str, max_tokens: int = 24000) -> list[dict]:
    if not os.path.exists(raw_path):
        print(f"  burtenshaw: not found at {raw_path}")
        return []
    events = []
    with open(raw_path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    chat = events_to_chat(events)
    if not chat:
        print("  burtenshaw: 0 loaded")
        return []
    msgs = clean_messages(chat.get("messages", []), PI_SYSTEM_PROMPT)
    if msgs is None or estimate_tokens(msgs) > max_tokens:
        print("  burtenshaw: 0 loaded after filtering")
        return []
    print("  burtenshaw: 1 loaded")
    return [{"messages": msgs, "source": "burtenshaw"}]


def load_my_traces(path: str, max_tokens: int = 24000) -> list[dict]:
    examples = []
    skipped = 0
    if not os.path.exists(path):
        return []
    with open(path) as f:
        for line in f:
            obj = json.loads(line)
            msgs = clean_messages(obj.get("messages", []), PI_SYSTEM_PROMPT)
            if msgs is None or estimate_tokens(msgs) > max_tokens:
                skipped += 1
                continue
            examples.append({"messages": msgs, "source": "my-agy-traces"})
    print(f"  my-agy-traces: {len(examples)} loaded, {skipped} skipped")
    return examples


def main():
    parser = argparse.ArgumentParser(description="Merge all datasets into clean train/eval splits")
    parser.add_argument("--output-dir", default="data", help="Output directory")
    parser.add_argument("--train-split", type=float, default=0.9)
    parser.add_argument("--max-tokens", type=int, default=24000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 60)
    print("MERGING AND CLEANING ALL DATASETS")
    print("=" * 60)

    all_examples: list[dict] = []

    voj_path = "data/raw/pi_sft_qwen3_24k.jsonl"
    if os.path.exists(voj_path):
        all_examples.extend(load_vojtavlas2(voj_path, args.max_tokens))

    all_examples.extend(load_pi_mono("data/raw/pi-mono", args.max_tokens))

    chat_path = "data/raw/pi-mono-chat.jsonl"
    if os.path.exists(chat_path):
        all_examples.extend(load_pi_mono_chat(chat_path, args.max_tokens))

    all_examples.extend(load_burtenshaw("data/raw/example.jsonl", args.max_tokens))

    personal_path = "data/raw/all_my_traces.jsonl"
    if os.path.exists(personal_path):
        all_examples.extend(load_my_traces(personal_path, args.max_tokens))

    seen = set()
    unique = []
    for ex in all_examples:
        h = example_hash(ex)
        if h not in seen:
            seen.add(h)
            unique.append(ex)

    dupes = len(all_examples) - len(unique)
    print(f"\nDeduplicated: removed {dupes} duplicates")
    print(f"Total clean unique examples: {len(unique)}")

    source_counts = Counter(ex.get("source", "unknown") for ex in unique)
    print("\nBy source:")
    for src, cnt in source_counts.most_common():
        print(f"  {src:20s} {cnt:6d} examples")

    random.seed(args.seed)
    random.shuffle(unique)

    split_idx = int(len(unique) * args.train_split)
    train = unique[:split_idx]
    eval_ = unique[split_idx:]

    train_path = os.path.join(args.output_dir, "train.jsonl")
    eval_path = os.path.join(args.output_dir, "eval.jsonl")

    with open(train_path, "w") as f:
        for ex in train:
            f.write(json.dumps(ex) + "\n")

    with open(eval_path, "w") as f:
        for ex in eval_:
            f.write(json.dumps(ex) + "\n")

    print("\n" + "=" * 60)
    print("MERGE COMPLETE")
    print("=" * 60)
    print(f"  Train: {len(train):,} examples -> {train_path}")
    print(f"  Eval:  {len(eval_):,} examples -> {eval_path}")


if __name__ == "__main__":
    main()
