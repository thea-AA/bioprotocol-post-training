#!/usr/bin/env python3
"""Evaluate a base model or LoRA adapter on the local ORD/ERR instruction sample.

This is a smoke evaluator. It does not replace the official BioProBench test
metrics; it verifies that the model can be loaded, generate answers, and
produce parseable ORD/ERR outputs.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from itertools import combinations
from pathlib import Path
from typing import Any

import torch


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(json.loads(line))
    return rows


def select_rows(rows: list[dict[str, Any]], limit: int | None, per_task_limit: int | None) -> list[dict[str, Any]]:
    if per_task_limit is None:
        return rows[:limit] if limit is not None else rows

    selected: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for row in rows:
        task = row["task"]
        current = counts.get(task, 0)
        if current >= per_task_limit:
            continue
        selected.append(row)
        counts[task] = current + 1
    return selected


def prompt_from_messages(tokenizer, messages: list[dict[str, str]]) -> str:
    prompt_messages = [msg for msg in messages if msg["role"] != "assistant"]
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        return tokenizer.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)
    return "\n".join(f"{msg['role'].upper()}: {msg['content']}" for msg in prompt_messages) + "\nASSISTANT:"


def normalize_generated(text: str) -> str:
    text = text.strip()
    if "[ANSWER_START]" in text and "[ANSWER_END]" in text:
        match = re.findall(r"\[ANSWER_START\](.*?)\[ANSWER_END\]", text, flags=re.DOTALL)
        if match:
            return match[-1].strip()
    return text


def parse_ord(text: str) -> list[int]:
    cleaned = normalize_generated(text)
    matches = re.findall(r"\[[\s\d,]+\]", cleaned)
    if matches:
        cleaned = matches[-1]
    value = ast.literal_eval(cleaned)
    if not isinstance(value, list):
        raise ValueError("ORD output is not a list")
    return [int(item) for item in value]


def parse_err(text: str) -> bool:
    cleaned = normalize_generated(text).lower()
    boxed = re.findall(r"\b(true|false)\b", cleaned)
    if boxed:
        return boxed[-1] == "true"
    if "true" in cleaned and "false" not in cleaned:
        return True
    if "false" in cleaned and "true" not in cleaned:
        return False
    if cleaned == "true":
        return True
    if cleaned == "false":
        return False
    raise ValueError("ERR output is not True/False")


def kendall_tau(gold: list[int], pred: list[int]) -> float:
    if len(gold) < 2:
        return 1.0
    gold_rank = {step: i for i, step in enumerate(gold)}
    pred_rank = {step: i for i, step in enumerate(pred)}
    total = 0
    concordant = 0
    for a, b in combinations(gold_rank.keys(), 2):
        total += 1
        if (gold_rank[a] - gold_rank[b]) * (pred_rank[a] - pred_rank[b]) > 0:
            concordant += 1
    return (2 * concordant - total) / total if total else 0.0


def pairwise_ordering_accuracy(gold: list[int], pred: list[int]) -> float:
    if len(gold) < 2:
        return 1.0
    gold_rank = {step: i for i, step in enumerate(gold)}
    pred_rank = {step: i for i, step in enumerate(pred)}
    total = 0
    correct = 0
    for a, b in combinations(gold_rank.keys(), 2):
        total += 1
        if (gold_rank[a] - gold_rank[b]) * (pred_rank[a] - pred_rank[b]) > 0:
            correct += 1
    return correct / total if total else 0.0


def edit_distance(a: list[int], b: list[int]) -> int:
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        dp[i][0] = i
    for j in range(len(b) + 1):
        dp[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[-1][-1]


def err_metrics(preds: list[bool], golds: list[bool]) -> dict[str, float]:
    tp = sum((p is False and g is False) for p, g in zip(preds, golds))
    fp = sum((p is False and g is True) for p, g in zip(preds, golds))
    fn = sum((p is True and g is False) for p, g in zip(preds, golds))
    accuracy = sum(p == g for p, g in zip(preds, golds)) / len(preds) if preds else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1}


def load_model(args: argparse.Namespace):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer_source = args.adapter_dir if args.adapter_dir else args.model_name
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant_config = None
    if args.load_in_4bit:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )

    base = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        quantization_config=quant_config,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
        trust_remote_code=True,
    )
    if args.adapter_dir:
        model = PeftModel.from_pretrained(base, args.adapter_dir)
    else:
        model = base
    model.eval()
    return tokenizer, model


def generate(tokenizer, model, prompt: str, max_new_tokens: int) -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated = output[0][inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def evaluate(rows: list[dict[str, Any]], generations: list[dict[str, Any]]) -> dict[str, Any]:
    ord_exact: list[float] = []
    ord_tau: list[float] = []
    ord_pairwise: list[float] = []
    ord_edit_distance: list[float] = []
    ord_norm_edit_distance: list[float] = []
    ord_failed = 0
    err_preds: list[bool] = []
    err_golds: list[bool] = []
    err_failed = 0

    for row, gen in zip(rows, generations):
        task = row["task"]
        text = gen["generated_text"]
        if task == "ORD":
            gold = [int(item) for item in row["answer"]]
            try:
                pred = parse_ord(text)
                if set(pred) != set(gold):
                    raise ValueError("ORD index set mismatch")
                ord_exact.append(1.0 if pred == gold else 0.0)
                ord_tau.append(kendall_tau(gold, pred))
                ord_pairwise.append(pairwise_ordering_accuracy(gold, pred))
                distance = edit_distance(gold, pred)
                ord_edit_distance.append(float(distance))
                ord_norm_edit_distance.append(distance / max(len(gold), 1))
            except Exception as exc:
                ord_failed += 1
                gen["parse_error"] = str(exc)
        elif task == "ERR":
            gold = bool(row["answer"])
            try:
                pred = parse_err(text)
                err_preds.append(pred)
                err_golds.append(gold)
            except Exception as exc:
                err_failed += 1
                gen["parse_error"] = str(exc)

    metrics: dict[str, Any] = {}
    ord_total = sum(1 for row in rows if row["task"] == "ORD")
    err_total = sum(1 for row in rows if row["task"] == "ERR")
    if ord_total:
        metrics["ORD"] = {
            "exact_match": sum(ord_exact) / len(ord_exact) if ord_exact else 0.0,
            "pairwise_ordering_accuracy": sum(ord_pairwise) / len(ord_pairwise) if ord_pairwise else 0.0,
            "kendall_tau": sum(ord_tau) / len(ord_tau) if ord_tau else 0.0,
            "edit_distance": sum(ord_edit_distance) / len(ord_edit_distance) if ord_edit_distance else 0.0,
            "normalized_edit_distance": (
                sum(ord_norm_edit_distance) / len(ord_norm_edit_distance) if ord_norm_edit_distance else 0.0
            ),
            "failed_parses": ord_failed,
            "total": ord_total,
        }
    if err_total:
        metrics["ERR"] = {
            **err_metrics(err_preds, err_golds),
            "failed_parses": err_failed,
            "total": err_total,
        }
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--adapter_dir", type=Path, default=None)
    parser.add_argument("--eval_file", type=Path, default=Path("data/processed/ord_err_instruction_sample.jsonl"))
    parser.add_argument("--out_dir", type=Path, default=Path("reports/eval_sft_sample"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--per_task_limit", type=int, default=20)
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--load_in_4bit", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_rows = read_jsonl(args.eval_file)
    rows = select_rows(all_rows, args.limit, args.per_task_limit)
    tokenizer, model = load_model(args)

    generations: list[dict[str, Any]] = []
    for idx, row in enumerate(rows, start=1):
        prompt = prompt_from_messages(tokenizer, row["messages"])
        text = generate(tokenizer, model, prompt, args.max_new_tokens)
        generations.append(
            {
                "id": row["id"],
                "task": row["task"],
                "answer": row["answer"],
                "generated_text": text,
            }
        )
        print(f"[{idx}/{len(rows)}] {row['task']} {row['id']}: {text[:120]}")

    metrics = evaluate(rows, generations)
    (args.out_dir / "generations.json").write_text(
        json.dumps(generations, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (args.out_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    scope_note = (
        "This evaluation uses a fixed BioProBench held-out subset prepared in the eval file."
        if "qwen3" in str(args.eval_file) or "eval" in args.eval_file.name
        else "This is a smoke evaluation on a local instruction sample, not a held-out BioProBench score."
    )
    lines = [
        "# Generation Evaluation",
        "",
        scope_note,
        "",
        f"- Model: `{args.model_name}`",
        f"- Adapter: `{args.adapter_dir if args.adapter_dir else 'none'}`",
        f"- Eval file: `{args.eval_file}`",
        f"- Limit: `{len(rows)}`",
        f"- Per-task limit: `{args.per_task_limit}`",
        "",
        "## Metrics",
        "",
        "```json",
        json.dumps(metrics, ensure_ascii=False, indent=2),
        "```",
    ]
    (args.out_dir / "metrics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Wrote {args.out_dir}")


if __name__ == "__main__":
    main()
