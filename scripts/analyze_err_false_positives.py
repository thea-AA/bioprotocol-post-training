#!/usr/bin/env python3
"""Analyze ERR false positives from saved Base/SFT/DPO generations."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from evaluate_sft_sample import parse_err, read_jsonl


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def by_id(items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {item["id"]: item for item in items}


def user_prompt(row: dict[str, Any]) -> str:
    for message in row["messages"]:
        if message["role"] == "user":
            return str(message["content"])
    return ""


def extract_target(prompt: str) -> str:
    if "Target step:" not in prompt:
        return ""
    return prompt.split("Target step:", 1)[1].split("\n\nContext:", 1)[0].strip()


def extract_context(prompt: str) -> str:
    if "Context:" not in prompt:
        return ""
    return prompt.split("Context:", 1)[1].split("\n\nReturn only", 1)[0].strip()


def truncate(text: str, limit: int = 360) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def safe_parse(text: str) -> bool | None:
    try:
        return parse_err(text)
    except Exception:
        return None


def categories_for(text: str) -> list[str]:
    lower = text.lower()
    categories: list[str] = []
    if re.search(r"\b\d+(\.\d+)?\s*(ul|µl|ml|l|m l|μl)\b", lower):
        categories.append("volume")
    if re.search(r"\b\d+(\.\d+)?\s*(mm|um|µm|nm|ng/ml|mg/ml|mmol|mm|m)\b", lower):
        categories.append("concentration_or_size")
    if re.search(r"\b\d+(\.\d+)?\s*(°c|c|degrees|room temperature|rt)\b", lower):
        categories.append("temperature")
    if re.search(r"\b\d+(\.\d+)?\s*(min|minutes|h|hr|hours|day|days|sec|seconds)\b", lower):
        categories.append("time")
    if re.search(r"\b\d+(\.\d+)?\s*(rpm|xg|× g|g\b|psi)\b", lower):
        categories.append("speed_or_pressure")
    if any(token in lower for token in ["centrifuge", "spin", "incubat", "wash", "resuspend", "pipette", "add ", "transfer"]):
        categories.append("routine_operation")
    if any(token in lower for token in ["medium", "buffer", "pbs", "edta", "antibody", "enzyme", "reagent", "solution", "dmso"]):
        categories.append("reagent_or_buffer")
    if any(token in lower for token in ["plate", "tube", "dish", "well", "syringe", "filter", "microplate", "chamber"]):
        categories.append("container_or_device")
    return categories or ["other"]


def build_cases(eval_rows: list[dict[str, Any]], generations: dict[str, dict[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for row in eval_rows:
        if row["task"] != "ERR":
            continue
        item_id = row["id"]
        if not all(item_id in generations[name] for name in generations):
            continue
        prompt = user_prompt(row)
        target = extract_target(prompt)
        context = extract_context(prompt)
        preds = {
            name: safe_parse(generations[name][item_id]["generated_text"])
            for name in generations
        }
        gold = bool(row["answer"])
        confusion = {}
        for name, pred in preds.items():
            if pred is None:
                confusion[name] = "parse_failure"
            elif pred is False and gold is False:
                confusion[name] = "tp_error_detected"
            elif pred is False and gold is True:
                confusion[name] = "fp_false_alarm"
            elif pred is True and gold is False:
                confusion[name] = "fn_missed_error"
            else:
                confusion[name] = "tn_correct_step"
        cases.append(
            {
                "id": item_id,
                "gold": gold,
                "target": target,
                "context": context,
                "preds": preds,
                "confusion": confusion,
                "categories": categories_for(f"{target} {context}"),
            }
        )
    return cases


def count_categories(cases: list[dict[str, Any]]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for case in cases:
        counts.update(case["categories"])
    return dict(counts.most_common())


def render_bool(value: bool | None) -> str:
    if value is None:
        return "parse_failed"
    return "False/error" if value is False else "True/correct"


def render_case(case: dict[str, Any], dpo_label: str) -> list[str]:
    return [
        f"### {case['id']}",
        "",
        f"- Gold：`{render_bool(case['gold'])}`",
        f"- Base：`{render_bool(case['preds']['Base'])}` / {case['confusion']['Base']}",
        f"- SFT：`{render_bool(case['preds']['SFT'])}` / {case['confusion']['SFT']}",
        f"- {dpo_label}：`{render_bool(case['preds'][dpo_label])}` / {case['confusion'][dpo_label]}",
        f"- Tags：`{', '.join(case['categories'])}`",
        "",
        "```text",
        f"Target step: {truncate(case['target'], 420)}",
        "",
        f"Context: {truncate(case['context'], 520)}",
        "```",
        "",
    ]


def write_markdown(summary: dict[str, Any], out: Path, dpo_label: str) -> None:
    lines = [
        "# Qwen3-4B ERR False Positive Analysis",
        "",
        f"本文档分析 300 ERR held-out subset 上 {dpo_label} 的 false positives 和 false negatives。分析只读取保存的 generation，不重新推理。",
        "",
        "## 总览",
        "",
        f"- ERR total：`{summary['total']}`",
        f"- {dpo_label} false positives：`{summary['dpo_false_positives']}`",
        f"- {dpo_label} false negatives：`{summary['dpo_false_negatives']}`",
        f"- SFT correct but {dpo_label} false alarm：`{summary['sft_correct_dpo_fp']}`",
        f"- Base and SFT correct but {dpo_label} false alarm：`{summary['base_sft_correct_dpo_fp']}`",
        "",
        "## False Positive 粗类型",
        "",
        "| Type | Count |",
        "| --- | ---: |",
    ]
    for name, count in summary["dpo_fp_categories"].items():
        lines.append(f"| {name} | {count} |")

    lines += [
        "",
        "## 判断",
        "",
        f"- {dpo_label} 的 ERR 行为需要结合 false positives、false negatives 和 F1 一起判断。",
        "- false positives 高发在包含具体 volume/time/temperature/reagent/container 的常规操作里；这些步骤看起来“容易挑错”，但 gold 是正确的。",
        "- 如果 false positives 偏高，下一轮应加入 correct-step preservation pairs；如果 false positives 下降但 false negatives 上升，则说明 preservation 压力过强，应降低 preservation 比例或加入更细的 hard-error recall pairs。",
        "",
        f"## SFT 正确但 {dpo_label} 误报的样例",
        "",
    ]
    for case in summary["examples"]["sft_correct_dpo_fp"]:
        lines.extend(render_case(case, dpo_label))

    lines += [
        f"## Base/SFT 都正确但 {dpo_label} 误报的样例",
        "",
    ]
    for case in summary["examples"]["base_sft_correct_dpo_fp"]:
        lines.extend(render_case(case, dpo_label))

    lines += [
        f"## {dpo_label} 仍漏报错误的样例",
        "",
    ]
    for case in summary["examples"]["dpo_fn"]:
        lines.extend(render_case(case, dpo_label))

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_file", type=Path, default=Path("data/qwen3/ord_err_eval_300.jsonl"))
    parser.add_argument("--base_generations", type=Path, default=Path("reports/eval_qwen3_4b_base_300/generations.json"))
    parser.add_argument("--sft_generations", type=Path, default=Path("reports/eval_qwen3_4b_sft_300/generations.json"))
    parser.add_argument("--dpo_v2_generations", type=Path, default=Path("reports/eval_qwen3_4b_dpo_v2_300/generations.json"))
    parser.add_argument("--dpo_label", default="DPO v2")
    parser.add_argument("--out", type=Path, default=Path("reports/qwen3_err_false_positive_analysis.md"))
    parser.add_argument("--json_out", type=Path, default=Path("reports/qwen3_err_false_positive_analysis.json"))
    args = parser.parse_args()

    generations = {
        "Base": by_id(read_json(args.base_generations)),
        "SFT": by_id(read_json(args.sft_generations)),
        args.dpo_label: by_id(read_json(args.dpo_v2_generations)),
    }
    cases = build_cases(read_jsonl(args.eval_file), generations)
    dpo_fp = [case for case in cases if case["confusion"][args.dpo_label] == "fp_false_alarm"]
    dpo_fn = [case for case in cases if case["confusion"][args.dpo_label] == "fn_missed_error"]
    sft_correct_dpo_fp = [
        case for case in dpo_fp if case["confusion"]["SFT"] == "tn_correct_step"
    ]
    base_sft_correct_dpo_fp = [
        case
        for case in dpo_fp
        if case["confusion"]["Base"] == "tn_correct_step" and case["confusion"]["SFT"] == "tn_correct_step"
    ]

    summary = {
        "total": len(cases),
        "dpo_label": args.dpo_label,
        "dpo_false_positives": len(dpo_fp),
        "dpo_false_negatives": len(dpo_fn),
        "dpo_v2_false_positives": len(dpo_fp),
        "dpo_v2_false_negatives": len(dpo_fn),
        "sft_correct_dpo_fp": len(sft_correct_dpo_fp),
        "base_sft_correct_dpo_fp": len(base_sft_correct_dpo_fp),
        "dpo_fp_categories": count_categories(dpo_fp),
        "sft_correct_dpo_fp_categories": count_categories(sft_correct_dpo_fp),
        "examples": {
            "sft_correct_dpo_fp": sft_correct_dpo_fp[:8],
            "base_sft_correct_dpo_fp": base_sft_correct_dpo_fp[:6],
            "dpo_fn": dpo_fn[:6],
        },
    }
    args.json_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown(summary, args.out, args.dpo_label)
    print(json.dumps({key: value for key, value in summary.items() if key != "examples"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
