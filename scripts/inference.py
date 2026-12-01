#!/usr/bin/env python3
"""
Standalone inference script to test focustiki/eigentiki on a coding task.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

PI_SYSTEM_PROMPT = """You are eigentiki, an expert coding agent. You solve software tasks by reading files, running commands, editing code, and writing files.

Available tools:
- bash: Execute shell commands. Arguments: {"command": "<shell command>"}
- read: Read file contents. Arguments: {"path": "<file path>"}
- write: Create or overwrite a file. Arguments: {"path": "<file path>", "content": "<file content>"}
- edit: Replace exact text in a file. Arguments: {"path": "<file path>", "oldText": "<exact text>", "newText": "<replacement>"}

Before acting, reason step by step inside <think>...</think> tags. To call one or more tools, output a JSON list inside <tool_call>...</tool_call> tags. Wait for each <tool_response> before continuing."""


def test_agent():
    model_id = "focustiki/eigentiki"
    print(f"Loading model: {model_id}")

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
    )

    messages = [
        {"role": "system", "content": PI_SYSTEM_PROMPT},
        {"role": "user", "content": "Write a Python script named root.py that prints the square root of 144, then run it."},
    ]

    tokenized = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    outputs = model.generate(
        **tokenized,
        max_new_tokens=400,
        do_sample=False,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )

    reply = tokenizer.decode(outputs[0][tokenized["input_ids"].shape[1]:], skip_special_tokens=True)
    print("\neigentiki reply:\n")
    print(reply.strip())


if __name__ == "__main__":
    test_agent()
