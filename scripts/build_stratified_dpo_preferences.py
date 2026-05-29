#!/usr/bin/env python3
"""Build train-only DPO v5 data with stratified ERR recall/preservation pressure."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from analyze_err_false_positives import categories_for, extract_context, extract_target, user_prompt
from build_preservation_dpo_preferences import build_preservation_pair, preservation_categories
from build_qwen3_preference_pairs import build_ord_pair, read_jsonl, summarize, write_jsonl
from build_recall_balanced_dpo_preferences import build_err_pair, with_prompt_separator


TARGET_CATEGORY_ORDER = [
    "volume",
    "routine_operation",
    "reagent_or_buffer",
    "container_or_device",
    "time",
    "temperature",
    "concentration_or_size",
    "speed_or_pressure",
    "other",
]

DEFAULT_PRESERVATION_QUOTAS = {
    "volume": 80,
    "routine_operation": 70,
    "reagent_or_buffer": 60,
    "container_or_device": 60,
    "time": 50,
    "temperature": 35,
    "concentration_or_size": 35,
    "speed_or_pressure": 15,
    "other": 10,
}


def primary_category(categories: list[str]) -> str:
    category_set = set(categories)
    for category in TARGET_CATEGORY_ORDER:
        if category in category_set:
            return category
    return categories[0] if categories else "other"


def err_categories(row: dict[str, Any]) -> list[str]:
    prompt = user_prompt(row)
    return categories_for(f"{extract_target(prompt)} {extract_context(prompt)}")


def is_parameter_hard_error(row: dict[str, Any]) -> bool:
    if row["task"] != "ERR" or bool(row["answer"]) is not False:
        return False
    categories = set(err_categories(row))
    return bool(categories.intersection(TARGET_CATEGORY_ORDER[:-1]))


def parse_quotas(value: str | None) -> dict[str, int]:
    if value is None:
        return dict(DEFAULT_PRESERVATION_QUOTAS)
    quotas: dict[str, int] = {}
    for item in value.split(","):
        if not item.strip():
            continue
        key, raw_count = item.split("=", 1)
        quotas[key.strip()] = int(raw_count)
    return quotas


def select_preservation_rows(rows: list[dict[str, Any]], quotas: dict[str, int]) -> dict[str, str]:
    selected: dict[str, str] = {}
    used_ids: set[str] = set()
    counts: Counter[str] = Counter()

    correct_rows = [
        row
        for row in rows
        if row["task"] == "ERR" and bool(row["answer"]) is True and preservation_categories(row)
    ]

    # First pass: assign each row to its primary category so high-frequency categories
    # cannot consume the whole preservation budget.
    for row in correct_rows:
        categories = preservation_categories(row)
        category = primary_category(categories)
        if counts[category] >= quotas.get(category, 0):
            continue
        selected[row["id"]] = category
        used_ids.add(row["id"])
        counts[category] += 1

    # Second pass: fill remaining tag budgets with rows that have secondary tags.
    for category in TARGET_CATEGORY_ORDER:
        quota = quotas.get(category, 0)
        if counts[category] >= quota:
            continue
        for row in correct_rows:
            if row["id"] in used_ids:
                continue
            if category not in preservation_categories(row):
                continue
            selected[row["id"]] = category
            used_ids.add(row["id"])
            counts[category] += 1
            if counts[category] >= quota:
                break

    return selected


def build_rows(
    instruction_rows: list[dict[str, Any]],
    error_repeat: int,
    hard_error_repeat: int,
    preservation_selection: dict[str, str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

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
                rows.append(boosted)

            if is_parameter_hard_error(row):
                categories = err_categories(row)
                for repeat_idx in range(hard_error_repeat):
                    hard = build_err_pair(row, source="parameter_hard_error_recall")
                    hard["id"] = f"{row['id']}#parameter_hard_error_recall_{repeat_idx}"
                    hard["chosen_reward"] = {
                        "correction_accuracy": 1.0,
                        "parameter_error_recall": 1.0,
                        "score": 1.35,
                    }
                    hard["rejected_reward"] = {
                        "correction_accuracy": 0.0,
                        "parameter_error_missed": -1.0,
                        "score": -1.05,
                    }
                    hard["reward_name"] = "parameter_hard_error_recall_reward"
                    hard["source"] = "parameter_hard_error_recall"
                    hard["hard_error_categories"] = categories
                    rows.append(hard)

        elif row["id"] in preservation_selection:
            pair = build_preservation_pair(row, 0)
            pair["id"] = f"{row['id']}#stratified_correct_step_preservation_0"
            pair["source"] = "stratified_train_correct_step_preservation"
            pair["reward_name"] = "stratified_correct_step_preservation_reward"
            pair["primary_preservation_category"] = primary_category(pair["preservation_categories"])
            pair["quota_preservation_category"] = preservation_selection[row["id"]]
            rows.append(pair)

    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--instruction_file", type=Path, default=Path("data/qwen3/ord_err_train.jsonl"))
    parser.add_argument("--error_repeat", type=int, default=1)
    parser.add_argument("--hard_error_repeat", type=int, default=1)
    parser.add_argument("--preservation_quotas", help="Comma-separated quotas, for example volume=80,time=50")
    parser.add_argument("--out", type=Path, default=Path("data/qwen3/ord_err_preference_pairs_train_stratified_v5.jsonl"))
    parser.add_argument("--manifest_out", type=Path, default=Path("data/qwen3/train_stratified_v5_preference_manifest.json"))
    args = parser.parse_args()

    instruction_rows = read_jsonl(args.instruction_file)
    quotas = parse_quotas(args.preservation_quotas)
    preservation_selection = select_preservation_rows(instruction_rows, quotas)
    rows = build_rows(instruction_rows, args.error_repeat, args.hard_error_repeat, preservation_selection)
    write_jsonl(rows, args.out)

    train_error_examples = [row for row in instruction_rows if row["task"] == "ERR" and bool(row["answer"]) is False]
    hard_error_examples = [row for row in train_error_examples if is_parameter_hard_error(row)]
    preservation_quota_counts = Counter(preservation_selection.values())
    preservation_primary_counts = Counter(
        primary_category(preservation_categories(row))
        for row in instruction_rows
        if row["id"] in preservation_selection
    )
    hard_error_category_counts: Counter[str] = Counter()
    for row in hard_error_examples:
        hard_error_category_counts.update(err_categories(row))

    manifest = {
        "instruction_file": str(args.instruction_file),
        "preference_out": str(args.out),
        "error_repeat": args.error_repeat,
        "hard_error_repeat": args.hard_error_repeat,
        "preservation_quotas": quotas,
        "train_error_examples": len(train_error_examples),
        "parameter_hard_error_examples": len(hard_error_examples),
        "added_error_recall_pairs": len(train_error_examples) * args.error_repeat,
        "added_parameter_hard_error_pairs": len(hard_error_examples) * args.hard_error_repeat,
        "selected_correct_preservation_examples": len(preservation_selection),
        "preservation_quota_counts": dict(sorted(preservation_quota_counts.items())),
        "preservation_primary_counts": dict(sorted(preservation_primary_counts.items())),
        "hard_error_category_counts": dict(sorted(hard_error_category_counts.items())),
        "eval_leakage": False,
        "prompt_suffix": "ASSISTANT:\\n",
        **summarize(rows),
    }
    args.manifest_out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
