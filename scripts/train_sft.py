#!/usr/bin/env python3
"""
Standalone SFT training script for eigentiki on google/gemma-2-9b-it.
Uses 4-bit QLoRA and exact turn-by-turn completion-only loss masking.
"""

import argparse
import json
import logging
import os

import torch
import yaml
from datasets import Dataset, load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    TrainingArguments,
)
from trl import SFTTrainer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

CHAT_TEMPLATE = (
    "{{ bos_token }}"
    "{% for message in messages %}"
    "{% if message['role'] == 'system' %}"
    "{{ '<|im_start|>system\\n' + (message['content'] | trim) + '<|im_end|>\\n' }}"
    "{% elif message['role'] == 'user' %}"
    "{{ '<|im_start|>user\\n' + (message['content'] | trim) + '<|im_end|>\\n' }}"
    "{% elif message['role'] == 'tool' %}"
    "{{ '<|im_start|>user\\n<tool_response>\\n' + (message['content'] | trim) + '\\n</tool_response><|im_end|>\\n' }}"
    "{% elif message['role'] == 'assistant' %}"
    "{% set content = (message['content'] or '') | trim %}"
    "{% if message.get('tool_calls') %}"
    "{% if content %}{% set body = content + '\\n<tool_call>\\n' + (message['tool_calls'] | tojson) + '\\n</tool_call>' %}"
    "{% else %}{% set body = '<tool_call>\\n' + (message['tool_calls'] | tojson) + '\\n</tool_call>' %}{% endif %}"
    "{% else %}{% set body = content %}{% endif %}"
    "{{ '<|im_start|>assistant\\n' + body + '<|im_end|>\\n' }}"
    "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
)


def build_masked_dataset(hf_split, tokenizer, max_seq_length: int):
    bos_id = tokenizer.bos_token_id
    asst_header_ids = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    nl_ids = tokenizer.encode("\n", add_special_tokens=False)

    def process_batch(examples):
        out_ids, out_mask, out_labels = [], [], []
        for messages in examples["messages"]:
            input_ids = [bos_id] if bos_id is not None else []
            labels = [-100] * len(input_ids)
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
                    tcs = msg.get("tool_calls")
                    if tcs:
                        tc_block = "<tool_call>\n" + json.dumps(tcs) + "\n</tool_call>"
                        body = (content + "\n" + tc_block) if content else tc_block
                    else:
                        body = content
                    if not body:
                        continue
                    body_ids = tokenizer.encode(f"{body}<|im_end|>", add_special_tokens=False)
                    input_ids.extend(asst_header_ids + body_ids + nl_ids)
                    labels.extend(([-100] * len(asst_header_ids)) + body_ids + ([-100] * len(nl_ids)))
            input_ids = input_ids[:max_seq_length]
            labels = labels[:max_seq_length]
            out_ids.append(input_ids)
            out_mask.append([1] * len(input_ids))
            out_labels.append(labels)
        return {"input_ids": out_ids, "attention_mask": out_mask, "labels": out_labels}

    tokenized = hf_split.map(process_batch, batched=True, remove_columns=hf_split.column_names)
    return tokenized.filter(lambda row: any(x != -100 for x in row["labels"]))


def parse_args():
    parser = argparse.ArgumentParser(description="SFT Training Pipeline for eigentiki")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument("--hub-model-id", type=str, default="focustiki/eigentiki")
    parser.add_argument("--resume-from", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = {}
    if os.path.exists(args.config):
        with open(args.config) as f:
            cfg = yaml.safe_load(f) or {}

    model_id = args.model or cfg.get("model", {}).get("name", "google/gemma-2-9b-it")
    max_seq_length = cfg.get("model", {}).get("max_seq_length", 4096)
    output_dir = args.output_dir or cfg.get("output", {}).get("checkpoint_dir", "./outputs/cli_run")

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.add_special_tokens({"additional_special_tokens": ["<|im_start|>", "<|im_end|>"]})
    tokenizer.eos_token = "<|im_end|>"
    tokenizer.chat_template = CHAT_TEMPLATE
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb_config, device_map="auto")
    model.resize_token_embeddings(len(tokenizer))
    model = prepare_model_for_kbit_training(model)

    lora_cfg = cfg.get("lora", {})
    peft_config = LoraConfig(
        r=lora_cfg.get("r", 16),
        lora_alpha=lora_cfg.get("alpha", 32),
        target_modules=lora_cfg.get(
            "target_modules",
            ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
        lora_dropout=lora_cfg.get("dropout", 0.0),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_config)

    dataset = load_dataset("json", data_files={"train": "data/train.jsonl", "test": "data/eval.jsonl"})
    train_raw = dataset["train"]
    eval_raw = dataset["test"]
    if args.max_samples:
        train_raw = train_raw.select(range(min(args.max_samples, len(train_raw))))
        eval_raw = eval_raw.select(range(min(args.max_samples, len(eval_raw))))

    train_tokenized = build_masked_dataset(train_raw, tokenizer, max_seq_length)
    eval_tokenized = build_masked_dataset(eval_raw, tokenizer, max_seq_length)
    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True)

    train_cfg = cfg.get("training", {})
    init_placeholder = Dataset.from_dict({"text": ["ok"] * 4})
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=init_placeholder,
        eval_dataset=init_placeholder,
        args=TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=train_cfg.get("epochs", 1),
            per_device_train_batch_size=train_cfg.get("batch_size", 4),
            gradient_accumulation_steps=train_cfg.get("gradient_accumulation", 4),
            learning_rate=float(train_cfg.get("learning_rate", 2e-4)),
            lr_scheduler_type=train_cfg.get("lr_scheduler", "cosine"),
            warmup_steps=train_cfg.get("warmup_steps", 20),
            bf16=train_cfg.get("bf16", True),
            gradient_checkpointing=train_cfg.get("gradient_checkpointing", True),
            save_strategy="steps",
            save_steps=train_cfg.get("save_steps", 50),
            eval_strategy="steps",
            eval_steps=train_cfg.get("eval_steps", 50),
            logging_steps=train_cfg.get("logging_steps", 10),
            report_to="wandb",
        ),
    )
    trainer.train_dataset = train_tokenized
    trainer.eval_dataset = eval_tokenized
    trainer.data_collator = collator

    trainer.train(resume_from_checkpoint=args.resume_from)
    trainer.model.save_pretrained(os.path.join(output_dir, "final_adapter"))
    tokenizer.save_pretrained(os.path.join(output_dir, "final_adapter"))

    if args.push_to_hub and args.hub_model_id:
        trainer.model.push_to_hub(args.hub_model_id)
        tokenizer.push_to_hub(args.hub_model_id)


if __name__ == "__main__":
    main()
