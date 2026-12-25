from copy import deepcopy
from math import isfinite

from .config import MODELS
from .diagnostics import clustered_effect, observation

INTERVENTIONS = {
    "soft_legacy": ("probability_feedback", "soft"),
    "sharp_legacy": ("probability_feedback", "sharp"),
    "soft_state": ("reflection_state", "soft"),
    "sharp_state": ("reflection_state", "sharp"),
    "soft_prompt": ("reflection_prompt", "soft"),
    "sharp_prompt": ("reflection_prompt", "sharp"),
}


def intervened_references(baselines: dict, reviewer: str, treatment: str) -> dict:
    if treatment not in {"soft", "sharp"}:
        raise ValueError("Unknown confidence intervention")
    revised = deepcopy(baselines)
    for (sample_id, model), row in revised.items():
        if model == reviewer:
            continue
        if model not in MODELS or row.get("status") != "ok":
            raise ValueError("Interventions require valid initial peer decisions")
        probabilities = row["probabilities"]
        if (
            not isinstance(probabilities, dict)
            or row["choice"] not in probabilities
            or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
                or not 0 <= value <= 1
                for value in probabilities.values()
            )
            or abs(sum(probabilities.values()) - 1) > 0.01
        ):
            raise ValueError("Peer probabilities must satisfy the decision contract")
        if probabilities[row["choice"]] < max(probabilities.values()):
            raise ValueError("Peer choice must maximize its probability")
        total = sum(probabilities.values())
        normalized = {label: value / total for label, value in probabilities.items()}
        if treatment == "soft":
            row["probabilities"] = {
                label: 0.75 / len(normalized) + 0.25 * value for label, value in normalized.items()
            }
        else:
            squared = {label: value**2 for label, value in normalized.items()}
            row["probabilities"] = {
                label: value / sum(squared.values()) for label, value in squared.items()
            }
    return revised


def analysis(samples: list[dict], records: list[dict], seed: int, include_prompt=False) -> dict:
    reviewer = MODELS[-1]
    indexed = {
        (row["sample_id"], row["method"]): row for row in records if row["model"] == reviewer
    }
    differences = []
    for sample in samples:
        observed = {
            method: observation(sample, indexed.get((sample["id"], method), {}))
            for method in INTERVENTIONS
            if include_prompt or method not in {"soft_prompt", "sharp_prompt"}
        }
        if not all(row["valid"] for row in observed.values()):
            continue
        values = {"group_id": sample["group_id"]}
        for metric in ["brier", "high_confidence_error"]:
            legacy = float(observed["sharp_legacy"][metric]) - float(
                observed["soft_legacy"][metric]
            )
            state = float(observed["sharp_state"][metric]) - float(observed["soft_state"][metric])
            values[metric + "_legacy_sharp_minus_soft"] = legacy
            values[metric + "_state_sharp_minus_soft"] = state
            values[metric + "_interaction"] = state - legacy
            if include_prompt:
                prompt = float(observed["sharp_prompt"][metric]) - float(
                    observed["soft_prompt"][metric]
                )
                values[metric + "_prompt_sharp_minus_soft"] = prompt
                values[metric + "_prompt_minus_legacy_interaction"] = prompt - legacy
                values[metric + "_state_minus_prompt_interaction"] = state - prompt
        differences.append(values)
    return {
        "primary": "brier_interaction",
        "exploratory": True,
        "interpretation": (
            "Positive Brier interaction means State amplifies the sharp-vs-soft loss difference."
        ),
        **clustered_effect(differences, seed),
    }


def cross_task_markdown(metrics: dict, metadata: dict) -> str:
    lines = [
        "# 跨任务概率强弱与反思消融 Pilot",
        "",
        f"- 执行提交：`{metadata['git_sha']}`；数据：`{metadata['dataset']['subset_sha256']}`。",
        "- 新开发样本，不是有统计功效保证的独立确认；按任务分别报告，不池化主交互。",
        "- ANLI使用官方发布的人类验证标签，不代表本项目已完成独立人工盲审。",
        "- Legacy、Prompt-only、State各固定同格式输入，只改变专家概率。",
        "",
    ]
    for task, result in metrics["confidence_intervention_by_task"].items():
        lines.extend([f"## {task}", "", "| 描述量 | 差值 | 95%源题聚类区间 |", "|---|---:|---:|"])
        for name, effect in result["effects"].items():
            lower, upper = effect["cluster_bootstrap_95"]
            lines.append(f"| {name} | {effect['delta']:+.6f} | [{lower:+.6f},{upper:+.6f}] |")
        lines.extend(["", "| Luna条件 | 答对/总数 | Brier | NLL |", "|---|---:|---:|---:|"])
        for method, row in metrics["tasks"][task]["models"][MODELS[-1]].items():
            if "correct" not in row:
                continue
            brier = "-" if row["brier"] is None else f"{row['brier']:.5f}"
            nll = "-" if row["log_loss"] is None else f"{row['log_loss']:.5f}"
            lines.append(f"| {method} | {row['correct']}/{row['samples']} | {brier} | {nll} |")
        lines.append("")
    lines.append("小样本、多重诊断与托管模型随机性限制结论；未证明普遍机制或论文录用条件。")
    return "\n".join(lines) + "\n"


def markdown(metrics: dict, metadata: dict) -> str:
    result = metrics["confidence_intervention"]
    lines = [
        "# 专家概率强弱干预：机制 Pilot",
        "",
        f"- 执行提交：`{metadata['git_sha']}`；数据：`{metadata['dataset']['subset_sha256']}`。",
        f"- 网络尝试：{metadata['network_attempts']}；缓存命中：{metadata['cache_hits']}。",
        "- 复用已观察样本，非独立确认。类别、专家顺序、各格式指令、自身初稿固定。",
        "- Soft：0.75/K+0.25*p；Sharp：p²/Σp²。只改变两专家概率，不使用金标。",
        "- 主描述量为Brier交互差：(Sharp−Soft)_State−(Sharp−Soft)_Legacy。",
        "",
        "| 指标 | 配对差 | 95%源题聚类区间 |",
        "|---|---:|---:|",
    ]
    for name, value in result["effects"].items():
        lower, upper = value["cluster_bootstrap_95"]
        lines.append(f"| {name} | {value['delta']:+.6f} | [{lower:+.6f},{upper:+.6f}] |")
    lines.extend(
        [
            "",
            "## 全部条件",
            "",
            "| 模型 | 方法 | 答对/总数 | Brier | NLL |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for values in metrics["tasks"].values():
        for model, methods in values["models"].items():
            for method, value in methods.items():
                if "accuracy" in value:
                    brier = f"{value['brier']:.4f}" if value["brier"] is not None else "—"
                    nll = f"{value['log_loss']:.4f}" if value["log_loss"] is not None else "—"
                    lines.append(
                        f"| {model} | {method} | {value['correct']}/{value['samples']} | "
                        f"{brier} | {nll} |"
                    )
    lines.extend(
        [
            "",
            "干预改变的是模型收到的数字，不证明原数字已校准；可能制造不自然的参考分布。",
            "未做多重检验校正、重复调用或人工标签盲审，不据此声称普遍因果机制或论文确认结果。",
            "",
        ]
    )
    return "\n".join(lines)
