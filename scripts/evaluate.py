#!/usr/bin/env python3
"""
Standalone evaluation script for the fine-tuned coding agent (eigentiki).
Checks <tool_call> JSON validity and tool selection accuracy on held-out eval rows.
"""

import argparse
import json
import logging
import re
from typing import Dict, List

import torch
from datasets import load_dataset
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate eigentiki on held-out agent traces.")
    parser.add_argument("--checkpoint", type=str, default="focustiki/eigentiki", help="Adapter repo or path.")
    parser.add_argument("--model", type=str, default="google/gemma-2-9b-it", help="Base model ID.")
    parser.add_argument("--eval-data", type=str, default="data/eval.jsonl", help="Eval JSONL path or HF dataset.")
    parser.add_argument("--num-samples", type=int, default=50, help="Number of samples to evaluate.")
    parser.add_argument("--output-file", type=str, default="evaluation_report.json", help="Output report JSON.")
    return parser.parse_args()


def load_model_and_tokenizer(base_model_path: str, adapter_path: str):
    logger.info(f"Loading tokenizer from {adapter_path}")
    tokenizer = AutoTokenizer.from_pretrained(adapter_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    logger.info(f"Loading base model {base_model_path} with adapter {adapter_path}")
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base_model, adapter_path)
    model.eval()
    return model, tokenizer


def parse_tool_calls_from_text(text: str):
    match = re.search(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(1))
    except json.JSONDecodeError:
        return "INVALID_JSON"


def evaluate_samples(model, tokenizer, dataset, num_samples: int) -> List[Dict]:
    results = []
    samples = dataset.select(range(min(num_samples, len(dataset))))

    for item in tqdm(samples, desc="Evaluating"):
        messages = item.get("messages", [])
        # Find first assistant turn to evaluate single-step prediction
        asst_idx = next((i for i, m in enumerate(messages) if m["role"] == "assistant"), None)
        if asst_idx is None or asst_idx == 0:
            continue
        prompt_msgs = messages[:asst_idx]
        gt_msg = messages[asst_idx]
        gt_tools = [
            tc.get("function", {}).get("name", "")
            for tc in (gt_msg.get("tool_calls") or [])
        ]

        tokenized = tokenizer.apply_chat_template(
            prompt_msgs,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)

        with torch.no_grad():
            gen = model.generate(
                **tokenized,
                max_new_tokens=512,
                do_sample=False,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )

        reply = tokenizer.decode(gen[0][tokenized["input_ids"].shape[1]:], skip_special_tokens=True)
        parsed = parse_tool_calls_from_text(reply)
        has_tag = parsed is not None
        valid_json = parsed not in (None, "INVALID_JSON")

        pred_tools = []
        if valid_json and isinstance(parsed, list):
            for tc in parsed:
                if isinstance(tc, dict):
                    fn = tc.get("function", {})
                    pred_tools.append(fn.get("name", "") if isinstance(fn, dict) else tc.get("name", ""))

        results.append(
            {
                "gt_tools": gt_tools,
                "pred_tools": pred_tools,
                "has_tag": has_tag,
                "valid_json": valid_json,
                "tool_match": bool(gt_tools) and (pred_tools[:1] == gt_tools[:1]),
                "generated": reply,
            }
        )
    return results


def main():
    args = parse_args()
    model, tokenizer = load_model_and_tokenizer(args.model, args.checkpoint)

    if args.eval_data.endswith(".jsonl") or args.eval_data.endswith(".json"):
        dataset = load_dataset("json", data_files=args.eval_data, split="train")
    else:
        dataset = load_dataset(args.eval_data, split="test")

    results = evaluate_samples(model, tokenizer, dataset, args.num_samples)
    tool_rows = [r for r in results if r["gt_tools"]]

    report = {
        "evaluated_samples": len(results),
        "tool_expected_samples": len(tool_rows),
        "tool_tag_rate": sum(r["has_tag"] for r in tool_rows) / max(len(tool_rows), 1),
        "valid_json_rate": sum(r["valid_json"] for r in tool_rows) / max(len(tool_rows), 1),
        "first_tool_match_rate": sum(r["tool_match"] for r in tool_rows) / max(len(tool_rows), 1),
        "samples": results[:10],
    }

    with open(args.output_file, "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"Saved evaluation report to {args.output_file}")


if __name__ == "__main__":
    main()
