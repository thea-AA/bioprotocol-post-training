#!/usr/bin/env python3
"""Analyze saved Qwen3 generations without rerunning inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from evaluate_sft_sample import (
    edit_distance,
    kendall_tau,
    pairwise_ordering_accuracy,
    parse_err,
    parse_ord,
    read_jsonl,
)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def by_id(items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {item["id"]: item for item in items}


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def ord_case(row: dict[str, Any], gen: dict[str, Any]) -> dict[str, Any]:
    gold = [int(item) for item in row["answer"]]
    text = gen["generated_text"]
    case: dict[str, Any] = {
        "id": row["id"],
        "gold": gold,
        "generated_text": text,
        "valid": False,
        "parse_error": None,
        "exact_match": 0.0,
        "pairwise_ordering_accuracy": 0.0,
        "kendall_tau": -1.0,
        "edit_distance": float(len(gold)),
        "normalized_edit_distance": 1.0,
    }
    try:
        pred = parse_ord(text)
        if set(pred) != set(gold) or len(pred) != len(gold):
            raise ValueError("ORD index set mismatch")
        case["pred"] = pred
        case["valid"] = True
        case["exact_match"] = 1.0 if pred == gold else 0.0
        case["pairwise_ordering_accuracy"] = pairwise_ordering_accuracy(gold, pred)
        case["kendall_tau"] = kendall_tau(gold, pred)
        distance = edit_distance(gold, pred)
        case["edit_distance"] = float(distance)
        case["normalized_edit_distance"] = distance / max(len(gold), 1)
    except Exception as exc:
        case["parse_error"] = str(exc)
    return case


def err_case(row: dict[str, Any], gen: dict[str, Any]) -> dict[str, Any]:
    gold = bool(row["answer"])
    text = gen["generated_text"]
    case: dict[str, Any] = {
        "id": row["id"],
        "gold": gold,
        "generated_text": text,
        "valid": False,
        "parse_error": None,
        "correct": False,
    }
    try:
        pred = parse_err(text)
        case["pred"] = pred
        case["valid"] = True
        case["correct"] = pred == gold
        if pred is False and gold is False:
            case["confusion"] = "tp_error_detected"
        elif pred is False and gold is True:
            case["confusion"] = "fp_false_alarm"
        elif pred is True and gold is False:
            case["confusion"] = "fn_missed_error"
        else:
            case["confusion"] = "tn_correct_step"
    except Exception as exc:
        case["parse_error"] = str(exc)
        case["confusion"] = "parse_failure"
    return case


def summarize_ord(cases: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(cases)
    valid = [case for case in cases if case["valid"]]
    failed = total - len(valid)
    return {
        "total": total,
        "valid": len(valid),
        "failed_parses": failed,
        "parse_failure_rate": failed / total if total else 0.0,
        "parsed_subset": {
            "exact_match": mean([case["exact_match"] for case in valid]),
            "pairwise_ordering_accuracy": mean([case["pairwise_ordering_accuracy"] for case in valid]),
            "kendall_tau": mean([case["kendall_tau"] for case in valid]),
            "edit_distance": mean([case["edit_distance"] for case in valid]),
            "normalized_edit_distance": mean([case["normalized_edit_distance"] for case in valid]),
        },
        "strict_all_cases": {
            "exact_match": mean([case["exact_match"] for case in cases]),
            "pairwise_ordering_accuracy": mean([case["pairwise_ordering_accuracy"] for case in cases]),
            "kendall_tau_zero_for_failure": mean([case["kendall_tau"] if case["valid"] else 0.0 for case in cases]),
            "kendall_tau_minus_one_for_failure": mean([case["kendall_tau"] for case in cases]),
            "normalized_edit_distance": mean([case["normalized_edit_distance"] for case in cases]),
        },
    }


def summarize_err(cases: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(cases)
    counts: dict[str, int] = {}
    for case in cases:
        counts[case["confusion"]] = counts.get(case["confusion"], 0) + 1
    tp = counts.get("tp_error_detected", 0)
    fp = counts.get("fp_false_alarm", 0)
    fn = counts.get("fn_missed_error", 0)
    tn = counts.get("tn_correct_step", 0)
    valid = tp + fp + fn + tn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "total": total,
        "valid": valid,
        "failed_parses": counts.get("parse_failure", 0),
        "confusion_counts": counts,
        "accuracy": (tp + tn) / valid if valid else 0.0,
        "precision_error_class": precision,
        "recall_error_class": recall,
        "f1_error_class": f1,
        "predicted_error_rate": (tp + fp) / valid if valid else 0.0,
        "gold_error_rate": (tp + fn) / valid if valid else 0.0,
    }


def build_analysis(eval_rows: list[dict[str, Any]], generations: list[dict[str, Any]]) -> dict[str, Any]:
    gen_by_id = by_id(generations)
    ord_cases: list[dict[str, Any]] = []
    err_cases: list[dict[str, Any]] = []
    for row in eval_rows:
        gen = gen_by_id.get(row["id"])
        if gen is None:
            continue
        if row["task"] == "ORD":
            ord_cases.append(ord_case(row, gen))
        elif row["task"] == "ERR":
            err_cases.append(err_case(row, gen))
    return {
        "ORD": summarize_ord(ord_cases),
        "ERR": summarize_err(err_cases),
        "cases": {
            "ORD_failed_examples": [case for case in ord_cases if not case["valid"]][:8],
            "ORD_worst_valid_examples": sorted(
                [case for case in ord_cases if case["valid"]],
                key=lambda case: (case["pairwise_ordering_accuracy"], case["normalized_edit_distance"]),
            )[:8],
            "ERR_false_negatives": [case for case in err_cases if case["confusion"] == "fn_missed_error"][:12],
            "ERR_false_positives": [case for case in err_cases if case["confusion"] == "fp_false_alarm"][:12],
        },
    }


def metric_delta(base: dict[str, Any], sft: dict[str, Any], path: list[str]) -> float:
    base_value: Any = base
    sft_value: Any = sft
    for key in path:
        base_value = base_value[key]
        sft_value = sft_value[key]
    return float(sft_value) - float(base_value)


def value_at(analysis: dict[str, Any], keys: list[str]) -> float:
    value: Any = analysis
    for key in keys:
        value = value[key]
    return float(value)


def write_metric_table(
    lines: list[str],
    analyses: dict[str, dict[str, Any]],
    rows: list[tuple[str, list[str]]],
    compare_to: str,
) -> None:
    names = list(analyses)
    delta_label = f"{compare_to}-SFT" if compare_to in analyses else "Delta"
    lines.append("| Metric | " + " | ".join(names) + f" | {delta_label} |")
    lines.append("| --- | " + " | ".join(["---:"] * len(names)) + " | ---: |")
    for label, keys in rows:
        values = {name: value_at(analysis, keys) for name, analysis in analyses.items()}
        delta = values[compare_to] - values["SFT"] if compare_to in values and "SFT" in values else 0.0
        rendered = " | ".join(f"{values[name]:.4f}" for name in names)
        lines.append(f"| {label} | {rendered} | {delta:+.4f} |")


def write_markdown(analyses: dict[str, dict[str, Any]], path: Path, dpo_label: str) -> None:
    lines = [
        "# Qwen3 Eval Strict Metrics and Error Analysis",
        "",
        "本文档从已经保存的 generation 文件重新计算指标，不重新跑推理。",
        "",
        "关键口径：`ORD` 的 strict all-case 指标把 parse failure 直接计入总分，避免只看 parsed-subset。",
        "",
        "## ORD Strict Metrics",
        "",
    ]
    ord_rows = [
        ("Parse failure rate", ["ORD", "parse_failure_rate"]),
        ("Strict exact match", ["ORD", "strict_all_cases", "exact_match"]),
        ("Strict pairwise ordering accuracy", ["ORD", "strict_all_cases", "pairwise_ordering_accuracy"]),
        ("Strict Kendall tau, failure=0", ["ORD", "strict_all_cases", "kendall_tau_zero_for_failure"]),
        ("Strict Kendall tau, failure=-1", ["ORD", "strict_all_cases", "kendall_tau_minus_one_for_failure"]),
        ("Strict normalized edit distance", ["ORD", "strict_all_cases", "normalized_edit_distance"]),
    ]
    write_metric_table(lines, analyses, ord_rows, dpo_label)

    lines += [
        "",
        "## ERR Confusion Analysis",
        "",
    ]
    err_rows = [
        ("Accuracy", ["ERR", "accuracy"]),
        ("Precision, error class", ["ERR", "precision_error_class"]),
        ("Recall, error class", ["ERR", "recall_error_class"]),
        ("F1, error class", ["ERR", "f1_error_class"]),
        ("Predicted error rate", ["ERR", "predicted_error_rate"]),
        ("Gold error rate", ["ERR", "gold_error_rate"]),
    ]
    write_metric_table(lines, analyses, err_rows, dpo_label)

    lines += [
        "",
        "Confusion counts:",
        "",
        "```json",
        json.dumps({name: analysis["ERR"]["confusion_counts"] for name, analysis in analyses.items()}, ensure_ascii=False, indent=2),
        "```",
        "",
        "## Interpretation",
        "",
        "- SFT 在 ORD strict all-case 指标上仍明显优于 Base，说明 Step Ordering 提升不是 parsed-subset artifact。",
        f"- {dpo_label} 对 ORD 的额外提升很小，主要作用不是排序能力，而是保持 SFT 的格式与排序收益。",
        f"- {dpo_label} 在 ERR 上需要同时看 precision 和 recall：如果 F1/recall 上升但 precision 下降，说明它在恢复漏报错误的同时增加了一些 false alarms。",
        "- 这些结论仍然是 held-out subset 结果，不是完整官方 BioProBench benchmark。",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_file", type=Path, default=Path("data/qwen3/ord_err_eval.jsonl"))
    parser.add_argument("--base_generations", type=Path, default=Path("reports/eval_qwen3_4b_base/generations.json"))
    parser.add_argument("--sft_generations", type=Path, default=Path("reports/eval_qwen3_4b_sft/generations.json"))
    parser.add_argument("--dpo_generations", type=Path, default=Path("reports/eval_qwen3_4b_dpo/generations.json"))
    parser.add_argument("--dpo_label", default="DPO")
    parser.add_argument("--out_dir", type=Path, default=Path("reports/qwen3_eval_analysis"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    eval_rows = read_jsonl(args.eval_file)
    base = build_analysis(eval_rows, read_json(args.base_generations))
    sft = build_analysis(eval_rows, read_json(args.sft_generations))
    analyses = {"Base": base, "SFT": sft}
    if args.dpo_generations.exists():
        analyses[args.dpo_label] = build_analysis(eval_rows, read_json(args.dpo_generations))
    (args.out_dir / "base_analysis.json").write_text(json.dumps(base, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out_dir / "sft_analysis.json").write_text(json.dumps(sft, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.dpo_label in analyses:
        (args.out_dir / "dpo_analysis.json").write_text(
            json.dumps(analyses[args.dpo_label], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    write_markdown(analyses, args.out_dir / "strict_metrics_and_error_analysis.md", args.dpo_label)
    print(
        json.dumps(
            {name.lower(): {"ORD": analysis["ORD"], "ERR": analysis["ERR"]} for name, analysis in analyses.items()},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
