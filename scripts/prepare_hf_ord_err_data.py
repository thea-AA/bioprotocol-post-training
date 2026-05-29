#!/usr/bin/env python3
"""Prepare ORD/ERR train and eval JSONL from the BioProBench HF dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

from datasets import load_dataset

from prepare_instruction_jsonl import answer_for, prompt_for


def normalize_context(item: dict[str, Any]) -> dict[str, Any]:
    value = item.get("context")
    if isinstance(value, str):
        try:
            item["context"] = json.loads(value)
        except json.JSONDecodeError:
            pass
    return item


def task_of(item: dict[str, Any]) -> str | None:
    if {"wrong_steps", "correct_steps"}.issubset(item):
        return "ORD"
    if {"corrupted_text", "corrected_text", "is_correct"}.issubset(item):
        return "ERR"
    return None


def iter_rows(dataset_name: str, split: str) -> Iterable[tuple[str, dict[str, Any]]]:
    ds = load_dataset(dataset_name, split=split, streaming=True)
    for raw in ds:
        item = normalize_context(dict(raw))
        task = task_of(item)
        if task is not None:
            yield task, item


def convert_item(task: str, item: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": item["id"],
        "task": task,
        "messages": [
            {"role": "system", "content": "You are a careful biological protocol assistant."},
            {"role": "user", "content": prompt_for(task, item)},
            {"role": "assistant", "content": json.dumps(answer_for(task, item), ensure_ascii=False)},
        ],
        "answer": answer_for(task, item),
    }


def collect(dataset_name: str, split: str, per_task_limit: int) -> list[dict[str, Any]]:
    counts = {"ORD": 0, "ERR": 0}
    rows: list[dict[str, Any]] = []
    for task, item in iter_rows(dataset_name, split):
        if counts[task] >= per_task_limit:
            continue
        rows.append(convert_item(task, item))
        counts[task] += 1
        if all(value >= per_task_limit for value in counts.values()):
            break
    missing = {task: per_task_limit - count for task, count in counts.items() if count < per_task_limit}
    if missing:
        raise RuntimeError(f"Not enough examples in {split}: {missing}")
    return rows


def write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", default="BioProBench/BioProBench")
    parser.add_argument("--train_per_task", type=int, default=1000)
    parser.add_argument("--eval_per_task", type=int, default=100)
    parser.add_argument("--train_out", type=Path, default=Path("data/qwen3/ord_err_train.jsonl"))
    parser.add_argument("--eval_out", type=Path, default=Path("data/qwen3/ord_err_eval.jsonl"))
    parser.add_argument("--manifest_out", type=Path, default=Path("data/qwen3/manifest.json"))
    args = parser.parse_args()

    train_rows = collect(args.dataset_name, "train", args.train_per_task)
    eval_rows = collect(args.dataset_name, "test", args.eval_per_task)
    write_jsonl(train_rows, args.train_out)
    write_jsonl(eval_rows, args.eval_out)

    manifest = {
        "dataset_name": args.dataset_name,
        "train_out": str(args.train_out),
        "eval_out": str(args.eval_out),
        "train_per_task": args.train_per_task,
        "eval_per_task": args.eval_per_task,
        "train_rows": len(train_rows),
        "eval_rows": len(eval_rows),
    }
    args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
