#!/usr/bin/env python3
"""Convert BioProBench task JSON files into instruction-tuning JSONL.

The output schema is deliberately simple:
{"id", "task", "messages", "answer"}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


TASK_FILES = {
    "PQA": "PQA_test.json",
    "ORD": "ORD_test.json",
    "ERR": "ERR_test.json",
    "GEN": "GEN_test.json",
}


def load_items(path: Path, limit: int | None) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if limit is not None:
        data = data[:limit]
    return data


def prompt_for(task: str, item: dict[str, Any]) -> str:
    if task == "PQA":
        return (
            "You will be given a multiple-choice question related to a biological protocol. "
            "Choose exactly one answer from the choices.\n\n"
            f"Question:\n{item['question']}\n\nChoices:\n{item['choices']}\n\n"
            "Return only the selected choice."
        )
    if task == "ORD":
        return (
            f"{item['question']}\n\nSteps:\n{item['wrong_steps']}\n\n"
            "Return only the correct order as a JSON list of original zero-based indices. "
            "Do not include explanation, markdown, or any extra text."
        )
    if task == "ERR":
        step = item["corrected_text"] if item["is_correct"] else item["corrupted_text"]
        return (
            "Determine whether the following target step in a biological protocol is correct.\n\n"
            f"Target step:\n{step}\n\nContext:\n{item['context']}\n\n"
            "Return only True or False. Do not include explanation, markdown, or any extra text."
        )
    if task == "GEN":
        return (
            f"{item['system_prompt']}\n{item['instruction']}\n\n"
            f"Protocol request:\n{item['input']}\n\n"
            "Return only the ordered protocol steps."
        )
    raise ValueError(f"Unsupported task: {task}")


def answer_for(task: str, item: dict[str, Any]) -> Any:
    if task == "PQA":
        return item["answer"]
    if task == "ORD":
        return [item["wrong_steps"].index(step) for step in item["correct_steps"]]
    if task == "ERR":
        return item["is_correct"]
    if task == "GEN":
        return "\n".join(item["output"])
    raise ValueError(f"Unsupported task: {task}")


def convert_task(data_dir: Path, task: str, limit: int | None) -> list[dict[str, Any]]:
    path = data_dir / TASK_FILES[task]
    rows = []
    for item in load_items(path, limit):
        rows.append(
            {
                "id": item["id"],
                "task": task,
                "messages": [
                    {"role": "system", "content": "You are a careful biological protocol assistant."},
                    {"role": "user", "content": prompt_for(task, item)},
                    {"role": "assistant", "content": json.dumps(answer_for(task, item), ensure_ascii=False)},
                ],
                "answer": answer_for(task, item),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("post_training/external/bioprotocolbench/Data"))
    parser.add_argument("--tasks", nargs="+", default=["ORD", "ERR"])
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--out", type=Path, default=Path("post_training/data/processed/instruction_sample.jsonl"))
    args = parser.parse_args()

    rows: list[dict[str, Any]] = []
    for task in args.tasks:
        rows.extend(convert_task(args.data_dir, task, args.limit))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
