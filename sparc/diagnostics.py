import math
import random
from collections import defaultdict

from .client import canonical, decode
from .config import MODELS

HIGH_CONFIDENCE = 0.9
NLL_FLOORS = (1e-15, 1e-6, 1e-3)


def observation(sample: dict, record: dict) -> dict:
    value = {"sample_id": sample["id"], "group_id": sample["group_id"], "valid": False}
    if record.get("status") != "ok":
        return value
    decode(
        canonical(
            {
                "answers": {
                    "result": {
                        "type": "choice",
                        "choice": record["choice"],
                        "probabilities": record["probabilities"],
                    }
                }
            }
        ),
        sample["options"],
    )
    probabilities = record["probabilities"]
    correct = record["choice"] == sample["gold"]
    confidence = probabilities[record["choice"]]
    value.update(
        valid=True,
        choice=record["choice"],
        correct=correct,
        confidence=confidence,
        gold_probability=probabilities[sample["gold"]],
        brier=sum(
            (probabilities[label] - (label == sample["gold"])) ** 2 for label in sample["options"]
        ),
        nll={
            str(floor): -math.log(max(probabilities[sample["gold"]], floor)) for floor in NLL_FLOORS
        },
        high_confidence_error=not correct and confidence >= HIGH_CONFIDENCE,
    )
    return value


def summarize(observed: list[dict]) -> dict:
    valid = [row for row in observed if row["valid"]]
    wrong = [row for row in valid if not row["correct"]]
    total = len(observed)
    high_errors = sum(row["high_confidence_error"] for row in valid)
    return {
        "samples": total,
        "valid": len(valid),
        "correct": sum(row["correct"] for row in valid),
        "accuracy": sum(row["correct"] for row in valid) / total if total else None,
        "brier": sum(row["brier"] for row in valid) / len(valid) if valid else None,
        "nll_floors": {
            str(floor): sum(row["nll"][str(floor)] for row in valid) / len(valid) if valid else None
            for floor in NLL_FLOORS
        },
        "wrong_valid": len(wrong),
        "wrong_confidence_mean": (
            sum(row["confidence"] for row in wrong) / len(wrong) if wrong else None
        ),
        "high_confidence_errors": high_errors,
        "high_confidence_error_rate": high_errors / total if total else None,
        "zero_gold_probability": sum(row["gold_probability"] == 0 for row in valid),
    }


def clustered_effect(differences: list[dict], seed: int) -> dict:
    if not differences:
        return {"paired_samples": 0, "source_groups": 0, "effects": {}}
    keys = sorted(set(differences[0]) - {"group_id"})
    groups = defaultdict(list)
    for row in differences:
        groups[row["group_id"]].append(row)
    grouped = list(groups.values())
    totals = [
        ({key: sum(row[key] for row in group) for key in keys}, len(group)) for group in grouped
    ]
    draws = {key: [] for key in keys}
    generator = random.Random(seed)
    for _ in range(2000):
        selected = [generator.choice(totals) for _ in totals]
        count = sum(size for _, size in selected)
        for key in keys:
            draws[key].append(sum(values[key] for values, _ in selected) / count)
    effects = {}
    for key in keys:
        draws[key].sort()
        effects[key] = {
            "delta": sum(row[key] for row in differences) / len(differences),
            "cluster_bootstrap_95": [draws[key][49], draws[key][1949]],
        }
    return {"paired_samples": len(differences), "source_groups": len(groups), "effects": effects}


def compare(before: list[dict], after: list[dict], seed: int) -> dict:
    previous = {row["sample_id"]: row for row in before}
    corrected, harmed, unchanged_wrong_increased = 0, 0, 0
    differences = []
    for current in after:
        original = previous.get(current["sample_id"], {})
        if not current["valid"] or not original.get("valid"):
            continue
        corrected += not original["correct"] and current["correct"]
        harmed += original["correct"] and not current["correct"]
        unchanged_wrong_increased += (
            not current["correct"]
            and original["choice"] == current["choice"]
            and current["confidence"] > original["confidence"] + 1e-12
        )
        differences.append(
            {
                "group_id": current["group_id"],
                "accuracy": int(current["correct"]) - int(original["correct"]),
                "brier": current["brier"] - original["brier"],
                "nll_1e-15": current["nll"]["1e-15"] - original["nll"]["1e-15"],
                "nll_0.001": current["nll"]["0.001"] - original["nll"]["0.001"],
                "high_confidence_error_rate": (
                    int(current["high_confidence_error"]) - int(original["high_confidence_error"])
                ),
            }
        )
    return {
        **clustered_effect(differences, seed),
        "corrected": corrected,
        "harmed": harmed,
        "unchanged_wrong_confidence_increased": unchanged_wrong_increased,
    }


def peer_stratum(sample: dict, baselines: dict, reviewer: str) -> str:
    experts = [baselines.get((sample["id"], model), {}) for model in MODELS if model != reviewer]
    if any(row.get("status") != "ok" for row in experts):
        return "unavailable"
    correct = sum(row["choice"] == sample["gold"] for row in experts)
    if correct == 2:
        return "both_correct"
    if correct == 1:
        return "one_correct"
    return (
        "both_wrong_agree"
        if experts[0]["choice"] == experts[1]["choice"]
        else "both_wrong_disagree"
    )


def diagnose(samples: list[dict], records: list[dict], seed: int) -> dict:
    if len({(row["sample_id"], row["model"], row["method"]) for row in records}) != len(records):
        raise ValueError("Duplicate evaluation identities cannot be diagnosed")
    baselines = {
        (row["sample_id"], row["model"]): row for row in records if row["method"] == "baseline"
    }
    result = {
        "schema_version": 1,
        "post_hoc": True,
        "high_confidence_threshold": HIGH_CONFIDENCE,
        "bootstrap_draws": 2000,
        "interpretation": (
            "Correctness is relative to inherited labels, not independently audited truth."
        ),
        "tasks": {},
    }
    for task in sorted({row["task"] for row in samples}):
        selected = [row for row in samples if row["task"] == task]
        identities = {row["id"] for row in selected}
        task_records = [row for row in records if row["sample_id"] in identities]
        models = {}
        for model in MODELS:
            methods = sorted(
                {row["method"] for row in task_records if row["model"] == model}
                - {"evidence_audit"}
            )
            observed = {}
            for method in methods:
                indexed = {
                    row["sample_id"]: row
                    for row in task_records
                    if row["model"] == model and row["method"] == method
                }
                observed[method] = [
                    observation(sample, indexed.get(sample["id"], {})) for sample in selected
                ]
            if "baseline" not in observed:
                raise ValueError("Diagnostics require each model's initial decisions")
            strata = {}
            for name in [
                "both_correct",
                "one_correct",
                "both_wrong_agree",
                "both_wrong_disagree",
                "unavailable",
            ]:
                members = {
                    row["id"] for row in selected if peer_stratum(row, baselines, model) == name
                }
                strata[name] = {
                    method: summarize([row for row in values if row["sample_id"] in members])
                    for method, values in observed.items()
                }
            models[model] = {
                "methods": {method: summarize(values) for method, values in observed.items()},
                "paired_vs_baseline": {
                    method: compare(observed["baseline"], values, seed)
                    for method, values in observed.items()
                    if method != "baseline"
                },
                "paired_vs_legacy": {
                    method: compare(observed["probability_feedback"], values, seed)
                    for method, values in observed.items()
                    if "probability_feedback" in observed
                    and method not in {"baseline", "probability_feedback"}
                },
                "peer_correctness_strata": strata,
            }
        result["tasks"][task] = {"samples": len(selected), "models": models}
    return result


def markdown(diagnostics: dict, metadata: dict) -> str:
    lines = [
        "# 概率反馈与结构化反思：过度自信诊断",
        "",
        f"- 原始运行：`{metadata['git_sha']}`；数据：`{metadata['dataset']['subset_sha256']}`。",
        "- 这是已观察数据的事后机制诊断，不是新的独立确认或因果证据。",
        "- 错误相对于继承金标；高置信错误定义为预测错误且所选类别概率≥0.9。",
        "- 高置信错误率以全部样本为分母；错误均置信度另报错误样本数，避免混淆分母。",
        "- 所有配对差仅对两条件概率都有效的样本计算，另报有效覆盖，按源题聚类bootstrap。",
        "",
    ]
    for task, values in diagnostics["tasks"].items():
        lines.extend(
            [
                f"## {task}",
                "",
                "| 模型 | 方法 | 答对/总数 | Brier | NLL | ≥0.9错误数 | 错误均置信度 |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for model, model_values in values["models"].items():
            for method, value in model_values["methods"].items():
                mean = value["wrong_confidence_mean"]
                confidence = f"{mean:.4f} (n={value['wrong_valid']})" if mean is not None else "—"
                brier = f"{value['brier']:.4f}" if value["brier"] is not None else "—"
                nll = value["nll_floors"]["1e-15"]
                loss = f"{nll:.4f}" if nll is not None else "—"
                lines.append(
                    f"| {model} | {method} | {value['correct']}/{value['samples']} | "
                    f"{brier} | {loss} | {value['high_confidence_errors']} | {confidence} |"
                )
            lines.extend(
                [
                    "",
                    f"### {model}：专家正确性分层",
                    "",
                    "| 分层 | 方法 | 答对/总数 | ≥0.9错误数 |",
                    "|---|---|---:|---:|",
                ]
            )
            for name, methods in model_values["peer_correctness_strata"].items():
                for method, value in methods.items():
                    if value["samples"]:
                        lines.append(
                            f"| {name} | {method} | {value['correct']}/{value['samples']} | "
                            f"{value['high_confidence_errors']} |"
                        )
            lines.append("")
    lines.extend(
        [
            "## 解释限制",
            "",
            "一致性不是真值。两专家共同不同意金标也可能来自标签噪声。",
            "分层是在金标可见后分析，不进入任何模型请求，也不能据此声称可上线的路由规则。",
            "错误均置信度可能因错误样本集合变化而变动；配对事件与proper score需同时检查。",
            "完整配对区间、零概率敏感性与分层数据见同目录diagnostics.json；未作多重检验校正。",
            "",
        ]
    )
    return "\n".join(lines)
