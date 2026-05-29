#!/usr/bin/env python3
"""Build train-only DPO data that targets ERR recall without eval leakage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from build_qwen3_preference_pairs import build_ord_pair, read_jsonl, summarize, write_jsonl


def prompt_text(row: dict[str, Any]) -> str:
    messages = [msg for msg in row["messages"] if msg["role"] != "assistant"]
    body = "\n".join(f"{msg['role'].upper()}: {msg['content']}" for msg in messages)
    return body.rstrip() + "\nASSISTANT:\n"


def with_prompt_separator(row: dict[str, Any]) -> dict[str, Any]:
    updated = dict(row)
    updated["prompt"] = row["prompt"].rstrip() + "\nASSISTANT:\n"
    updated["chosen"] = str(row["chosen"]).strip()
    updated["rejected"] = str(row["rejected"]).strip()
    return updated


def build_err_pair(row: dict[str, Any], source: str = "gold_binary_label_vs_opposite_label") -> dict[str, Any]:
    gold = bool(row["answer"])
    chosen = "True" if gold else "False"
    rejected = "False" if gold else "True"
    return {
        "id": row["id"],
        "task": "ERR",
        "prompt": prompt_text(row),
        "chosen": chosen,
        "rejected": rejected,
        "chosen_reward": {"correction_accuracy": 1.0, "score": 1.0},
        "rejected_reward": {"correction_accuracy": 0.0, "score": 0.0},
        "reward_name": "correction_reward" if source == "gold_binary_label_vs_opposite_label" else "error_recall_boost_reward",
        "source": source,
    }


def build_rows(instruction_rows: list[dict[str, Any]], error_repeat: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in instruction_rows:
        if row["task"] == "ORD":
            rows.append(with_prompt_separator(build_ord_pair(row)))
        elif row["task"] == "ERR":
            rows.append(build_err_pair(row))
            if bool(row["answer"]) is False:
                for repeat_idx in range(error_repeat):
                    boosted = build_err_pair(row, source="train_error_recall_boost")
                    boosted["id"] = f"{row['id']}#train_error_recall_boost_{repeat_idx}"
                    boosted["chosen_reward"] = {
                        "correction_accuracy": 1.0,
                        "missed_error_penalty_avoided": 1.0,
                        "score": 1.25,
                    }
                    boosted["rejected_reward"] = {
                        "correction_accuracy": 0.0,
                        "missed_error_penalty": -1.0,
                        "score": -1.0,
                    }
                    rows.append(boosted)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--instruction_file", type=Path, default=Path("data/qwen3/ord_err_train.jsonl"))
    parser.add_argument("--error_repeat", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("data/qwen3/ord_err_preference_pairs_train_recall_v2.jsonl"))
    parser.add_argument("--manifest_out", type=Path, default=Path("data/qwen3/train_recall_v2_preference_manifest.json"))
    args = parser.parse_args()

    instruction_rows = read_jsonl(args.instruction_file)
    rows = build_rows(instruction_rows, args.error_repeat)
    write_jsonl(rows, args.out)

    err_false = sum(1 for row in instruction_rows if row["task"] == "ERR" and bool(row["answer"]) is False)
    manifest = {
        "instruction_file": str(args.instruction_file),
        "preference_out": str(args.out),
        "error_repeat": args.error_repeat,
        "train_error_examples": err_false,
        "added_error_recall_pairs": err_false * args.error_repeat,
        "eval_leakage": False,
        "prompt_suffix": "ASSISTANT:\\n",
        **summarize(rows),
    }
    args.manifest_out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
