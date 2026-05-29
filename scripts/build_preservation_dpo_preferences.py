#!/usr/bin/env python3
"""Build train-only DPO v3 data with ERR recall and correct-step preservation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from analyze_err_false_positives import categories_for, extract_context, extract_target, user_prompt
from build_qwen3_preference_pairs import build_ord_pair, read_jsonl, summarize, write_jsonl
from build_recall_balanced_dpo_preferences import build_err_pair, with_prompt_separator


PRESERVATION_TAGS = {
    "volume",
    "time",
    "temperature",
    "concentration_or_size",
    "speed_or_pressure",
    "routine_operation",
    "reagent_or_buffer",
    "container_or_device",
}


def preservation_categories(row: dict[str, Any]) -> list[str]:
    prompt = user_prompt(row)
    return categories_for(f"{extract_target(prompt)} {extract_context(prompt)}")


def should_add_preservation_pair(row: dict[str, Any]) -> bool:
    if row["task"] != "ERR" or bool(row["answer"]) is not True:
        return False
    return bool(PRESERVATION_TAGS.intersection(preservation_categories(row)))


def build_preservation_pair(row: dict[str, Any], repeat_idx: int) -> dict[str, Any]:
    pair = build_err_pair(row, source="correct_step_preservation")
    categories = preservation_categories(row)
    pair["id"] = f"{row['id']}#correct_step_preservation_{repeat_idx}"
    pair["chosen_reward"] = {
        "correction_accuracy": 1.0,
        "false_alarm_penalty_avoided": 1.0,
        "score": 1.2,
    }
    pair["rejected_reward"] = {
        "correction_accuracy": 0.0,
        "false_alarm_penalty": -1.0,
        "score": -0.75,
    }
    pair["reward_name"] = "correct_step_preservation_reward"
    pair["source"] = "train_correct_step_preservation"
    pair["preservation_categories"] = categories
    return pair


def build_rows(
    instruction_rows: list[dict[str, Any]],
    error_repeat: int,
    preservation_repeat: int,
    max_preservation_pairs: int | None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    preservation_pairs_added = 0
    for row in instruction_rows:
        if row["task"] == "ORD":
            rows.append(with_prompt_separator(build_ord_pair(row)))
            continue
        if row["task"] != "ERR":
            continue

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
                boosted["reward_name"] = "error_recall_boost_reward"
                boosted["source"] = "train_error_recall_boost"
                rows.append(boosted)
        elif should_add_preservation_pair(row):
            for repeat_idx in range(preservation_repeat):
                if max_preservation_pairs is not None and preservation_pairs_added >= max_preservation_pairs:
                    break
                rows.append(build_preservation_pair(row, repeat_idx))
                preservation_pairs_added += 1
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--instruction_file", type=Path, default=Path("data/qwen3/ord_err_train.jsonl"))
    parser.add_argument("--error_repeat", type=int, default=1)
    parser.add_argument("--preservation_repeat", type=int, default=1)
    parser.add_argument("--max_preservation_pairs", type=int)
    parser.add_argument("--out", type=Path, default=Path("data/qwen3/ord_err_preference_pairs_train_recall_preserve_v3.jsonl"))
    parser.add_argument("--manifest_out", type=Path, default=Path("data/qwen3/train_recall_preserve_v3_preference_manifest.json"))
    args = parser.parse_args()

    instruction_rows = read_jsonl(args.instruction_file)
    rows = build_rows(
        instruction_rows,
        args.error_repeat,
        args.preservation_repeat,
        args.max_preservation_pairs,
    )
    write_jsonl(rows, args.out)

    train_error_examples = sum(1 for row in instruction_rows if row["task"] == "ERR" and bool(row["answer"]) is False)
    train_correct_examples = [row for row in instruction_rows if should_add_preservation_pair(row)]
    category_counts: dict[str, int] = {}
    for row in train_correct_examples:
        for category in preservation_categories(row):
            category_counts[category] = category_counts.get(category, 0) + 1
    manifest = {
        "instruction_file": str(args.instruction_file),
        "preference_out": str(args.out),
        "error_repeat": args.error_repeat,
        "preservation_repeat": args.preservation_repeat,
        "max_preservation_pairs": args.max_preservation_pairs,
        "train_error_examples": train_error_examples,
        "added_error_recall_pairs": train_error_examples * args.error_repeat,
        "train_correct_preservation_examples": len(train_correct_examples),
        "added_correct_preservation_pairs": sum(
            1 for row in rows if row.get("reward_name") == "correct_step_preservation_reward"
        ),
        "preservation_category_counts": dict(sorted(category_counts.items())),
        "eval_leakage": False,
        "prompt_suffix": "ASSISTANT:\\n",
        **summarize(rows),
    }
    args.manifest_out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
