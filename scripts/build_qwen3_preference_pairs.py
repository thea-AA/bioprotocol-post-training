#!/usr/bin/env python3
"""Build DPO-style preference pairs with lightweight reward annotations."""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def prompt_text(row: dict[str, Any]) -> str:
    messages = [msg for msg in row["messages"] if msg["role"] != "assistant"]
    return "\n".join(f"{msg['role'].upper()}: {msg['content']}" for msg in messages)


def pairwise_accuracy(gold: list[int], pred: list[int]) -> float:
    if len(gold) < 2 or set(gold) != set(pred):
        return 0.0
    gold_rank = {step: i for i, step in enumerate(gold)}
    pred_rank = {step: i for i, step in enumerate(pred)}
    correct = 0
    total = 0
    for a, b in combinations(gold_rank.keys(), 2):
        total += 1
        if (gold_rank[a] - gold_rank[b]) * (pred_rank[a] - pred_rank[b]) > 0:
            correct += 1
    return correct / total if total else 1.0


def kendall_tau(gold: list[int], pred: list[int]) -> float:
    if len(gold) < 2 or set(gold) != set(pred):
        return -1.0
    pairwise = pairwise_accuracy(gold, pred)
    return 2 * pairwise - 1


def ordering_reward(gold: list[int], pred: list[int]) -> dict[str, float | bool]:
    valid = set(gold) == set(pred) and len(gold) == len(pred)
    pairwise = pairwise_accuracy(gold, pred)
    tau = kendall_tau(gold, pred)
    normalized_tau = (tau + 1) / 2
    score = 0.55 * pairwise + 0.45 * normalized_tau
    if not valid:
        score -= 1.0
    return {
        "valid_permutation": valid,
        "pairwise_ordering_accuracy": pairwise,
        "kendall_tau": tau,
        "score": score,
    }


def ord_rejected_candidates(gold: list[int]) -> list[list[int]]:
    size = len(gold)
    candidates = [
        list(range(size)),
        list(reversed(gold)),
        gold[1:] + gold[:1] if size else [],
    ]
    if size >= 2:
        swapped = gold[:]
        swapped[0], swapped[1] = swapped[1], swapped[0]
        candidates.append(swapped)
    if size >= 4:
        middle_swap = gold[:]
        middle = size // 2
        middle_swap[middle - 1], middle_swap[middle] = middle_swap[middle], middle_swap[middle - 1]
        candidates.append(middle_swap)

    unique: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    for candidate in candidates:
        key = tuple(candidate)
        if key != tuple(gold) and key not in seen:
            unique.append(candidate)
            seen.add(key)
    return unique or [list(reversed(gold))]


def build_ord_pair(row: dict[str, Any]) -> dict[str, Any]:
    gold = [int(item) for item in row["answer"]]
    chosen_reward = ordering_reward(gold, gold)
    rejected = min(
        ord_rejected_candidates(gold),
        key=lambda candidate: float(ordering_reward(gold, candidate)["score"]),
    )
    rejected_reward = ordering_reward(gold, rejected)
    return {
        "id": row["id"],
        "task": "ORD",
        "prompt": prompt_text(row),
        "chosen": json.dumps(gold, ensure_ascii=False),
        "rejected": json.dumps(rejected, ensure_ascii=False),
        "chosen_reward": chosen_reward,
        "rejected_reward": rejected_reward,
        "reward_name": "ordering_consistency_reward",
        "source": "gold_order_vs_low_reward_candidate",
    }


def build_err_pair(row: dict[str, Any]) -> dict[str, Any]:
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
        "reward_name": "correction_reward",
        "source": "gold_binary_label_vs_opposite_label",
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["task"]] = counts.get(row["task"], 0) + 1
    return {
        "rows": len(rows),
        "task_counts": counts,
        "reward_names": sorted({row["reward_name"] for row in rows}),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--instruction_file", type=Path, default=Path("data/qwen3/ord_err_train.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("data/qwen3/ord_err_preference_pairs.jsonl"))
    parser.add_argument("--manifest_out", type=Path, default=Path("data/qwen3/preference_manifest.json"))
    args = parser.parse_args()

    pairs: list[dict[str, Any]] = []
    for row in read_jsonl(args.instruction_file):
        if row["task"] == "ORD":
            pairs.append(build_ord_pair(row))
        elif row["task"] == "ERR":
            pairs.append(build_err_pair(row))

    write_jsonl(pairs, args.out)
    manifest = {
        "instruction_file": str(args.instruction_file),
        "preference_out": str(args.out),
        **summarize(pairs),
    }
    args.manifest_out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
