import math
import random
from collections import defaultdict
from itertools import product

from . import confidence
from .config import MODELS
from .study import Study


def score(samples: list[dict], records: list[dict]) -> dict:
    indexed = {row["sample_id"]: row for row in records}
    correct = 0
    briers, losses, calibrated = [], [], []
    for sample in samples:
        record = indexed.get(sample["id"], {})
        if record.get("status") != "ok":
            continue
        probabilities = record["probabilities"]
        is_correct = record["choice"] == sample["gold"]
        correct += is_correct
        briers.append(
            sum(
                (probabilities[label] - (label == sample["gold"])) ** 2
                for label in sample["options"]
            )
        )
        losses.append(-math.log(max(probabilities[sample["gold"]], 1e-15)))
        calibrated.append((probabilities[record["choice"]], is_correct))
    ece = 0.0
    for bin_number in range(10):
        members = [
            (confidence, outcome)
            for confidence, outcome in calibrated
            if min(int(confidence * 10), 9) == bin_number
        ]
        if members:
            ece += abs(sum(confidence - outcome for confidence, outcome in members)) / len(
                calibrated
            )
    return {
        "samples": len(samples),
        "valid": len(briers),
        "correct": correct,
        "accuracy": correct / len(samples),
        "brier": sum(briers) / len(briers) if briers else None,
        "log_loss": sum(losses) / len(losses) if losses else None,
        "ece_10": ece if calibrated else None,
    }


def paired(samples: list[dict], baseline: list[dict], reviewed: list[dict], seed: int) -> dict:
    original = {row["sample_id"]: row for row in baseline}
    updated = {row["sample_id"]: row for row in reviewed}
    groups = defaultdict(list)
    corrected, harmed, both_valid = 0, 0, 0
    for sample in samples:
        before, after = original.get(sample["id"], {}), updated.get(sample["id"], {})
        before_ok = before.get("status") == "ok" and before.get("choice") == sample["gold"]
        after_ok = after.get("status") == "ok" and after.get("choice") == sample["gold"]
        if before.get("status") == "ok" and after.get("status") == "ok":
            both_valid += 1
            corrected += not before_ok and after_ok
            harmed += before_ok and not after_ok
        groups[sample["group_id"]].append(int(after_ok) - int(before_ok))
    values = list(groups.values())
    generator = random.Random(seed)
    draws = []
    for _ in range(2000):
        selected = [generator.choice(values) for _ in values]
        draws.append(sum(sum(group) for group in selected) / sum(map(len, selected)))
    draws.sort()
    return {
        "accuracy_delta": sum(sum(group) for group in values) / len(samples),
        "cluster_bootstrap_95": [draws[49], draws[1949]],
        "independent_groups": len(values),
        "both_valid": both_valid,
        "corrected": corrected,
        "harmed": harmed,
    }


def source_randomization(
    samples: list[dict], baseline: list[dict], reviewed: list[dict], seed: int
) -> dict:
    original = {row["sample_id"]: row for row in baseline}
    updated = {row["sample_id"]: row for row in reviewed}
    groups = defaultdict(int)
    for sample in samples:
        before, after = original.get(sample["id"], {}), updated.get(sample["id"], {})
        before_ok = before.get("status") == "ok" and before.get("choice") == sample["gold"]
        after_ok = after.get("status") == "ok" and after.get("choice") == sample["gold"]
        groups[sample["group_id"]] += int(after_ok) - int(before_ok)
    weights = [value for value in groups.values() if value]
    observed = abs(sum(weights))
    if len(weights) <= 16:
        outcomes = product((-1, 1), repeat=len(weights))
        count = sum(
            abs(sum(sign * weight for sign, weight in zip(signs, weights))) >= observed
            for signs in outcomes
        )
        draws = 2 ** len(weights)
        probability = count / draws
        method = "exact_source_sign_flip"
    else:
        generator = random.Random(seed)
        draws = 20000
        count = sum(
            abs(sum(generator.choice((-1, 1)) * weight for weight in weights)) >= observed
            for _ in range(draws)
        )
        probability = (count + 1) / (draws + 1)
        method = "monte_carlo_source_sign_flip"
    return {
        "p_two_sided": probability,
        "method": method,
        "draws": draws,
        "nonzero_source_groups": len(weights),
        "assumption": "Arm exchangeability under the null at the source-group level.",
    }


def analyze(samples: list[dict], records: list[dict], seed: int, study="pilot") -> dict:
    specification = Study.named(study)
    tasks = {}
    for task in sorted({sample["task"] for sample in samples}):
        selected = [sample for sample in samples if sample["task"] == task]
        identities = {sample["id"] for sample in selected}
        task_records = [row for row in records if row["sample_id"] in identities]
        baselines = {
            (row["sample_id"], row["model"]): row
            for row in task_records
            if row["method"] == "baseline"
        }
        models = {}
        for model in MODELS:
            methods = {}
            own_baseline = [
                row for row in task_records if row["model"] == model and row["method"] == "baseline"
            ]
            for method in specification.methods_for(model):
                chosen = [
                    row for row in task_records if row["model"] == model and row["method"] == method
                ]
                methods[method] = score(selected, chosen)
                if method != "baseline":
                    methods[method]["paired_vs_baseline"] = paired(
                        selected, own_baseline, chosen, seed
                    )
            if model not in specification.reviewers or study == "confidence-mechanism":
                models[model] = methods
                continue
            label_method = (
                "reflection_labels" if study.startswith("reflection-") else "label_feedback"
            )
            probability_method = (
                "reflection_state" if study.startswith("reflection-") else "probability_feedback"
            )
            methods["probability_vs_labels"] = paired(
                selected,
                [
                    row
                    for row in task_records
                    if row["model"] == model and row["method"] == label_method
                ],
                [
                    row
                    for row in task_records
                    if row["model"] == model and row["method"] == probability_method
                ],
                seed,
            )
            models[model] = methods
        ensembles = {}
        for name, members in [("all_three", MODELS)] + [
            ("experts_for:" + model, tuple(expert for expert in MODELS if expert != model))
            for model in MODELS
        ]:
            averaged = []
            for sample in selected:
                predictions = [baselines.get((sample["id"], model), {}) for model in members]
                if any(row.get("status") != "ok" for row in predictions):
                    continue
                probabilities = {
                    label: sum(row["probabilities"][label] for row in predictions) / len(members)
                    for label in sample["options"]
                }
                averaged.append(
                    {
                        "sample_id": sample["id"],
                        "status": "ok",
                        "probabilities": probabilities,
                        "choice": max(probabilities, key=probabilities.get),
                    }
                )
            ensembles[name] = score(selected, averaged)
        tasks[task] = {"models": models, "probability_average": ensembles}
    metrics = {"schema_version": 1, "tasks": tasks}
    if study == "confidence-mechanism":
        metrics["confidence_intervention"] = confidence.analysis(samples, records, seed)
    if study == "cross-task-confidence":
        metrics["confidence_intervention_by_task"] = {
            task: confidence.analysis(
                [sample for sample in samples if sample["task"] == task],
                records,
                seed,
                include_prompt=True,
            )
            for task in tasks
        }
    if study == "halu-confirmation":
        reviewer = specification.reviewers[0]
        reviewed = [
            row
            for row in records
            if row["model"] == reviewer and row["method"] == "probability_feedback"
        ]
        labels = [
            row for row in records if row["model"] == reviewer and row["method"] == "label_feedback"
        ]
        shuffled = [
            row
            for row in records
            if row["model"] == reviewer and row["method"] == "shuffled_probability_feedback"
        ]
        metrics["confirmation"] = {
            "reviewer": reviewer,
            "primary": {
                "comparison": "probability_feedback_vs_label_feedback",
                **paired(samples, labels, reviewed, seed),
                "randomization": source_randomization(samples, labels, reviewed, seed),
                "alpha_two_sided": 0.05,
            },
            "probability_vs_shuffled": paired(samples, shuffled, reviewed, seed),
        }
    if study.startswith("reflection-"):
        reviewer = specification.reviewers[0]
        selected = {
            method: [row for row in records if row["model"] == reviewer and row["method"] == method]
            for method in specification.methods_for(reviewer)
        }
        comparisons = {
            name: paired(samples, selected[before], selected[after], seed)
            for name, before, after in [
                ("prompt_vs_legacy", "probability_feedback", "reflection_prompt"),
                ("state_vs_legacy", "probability_feedback", "reflection_state"),
                ("state_vs_prompt", "reflection_prompt", "reflection_state"),
                ("state_vs_labels", "reflection_labels", "reflection_state"),
                ("audit_vs_state", "reflection_state", "audit_reflection"),
            ]
        }
        primary = comparisons["state_vs_legacy"]
        metrics["reflection"] = {
            "stage": study,
            "primary": {
                "comparison": "reflection_state_vs_legacy_probability_feedback",
                **primary,
                "randomization": source_randomization(
                    samples, selected["probability_feedback"], selected["reflection_state"], seed
                ),
                "confirmatory": study == "reflection-confirmation",
            },
            "comparisons": comparisons,
            "audit_choices": {
                label: sum(
                    row.get("choice") == label
                    for row in records
                    if row["method"] == "evidence_audit" and row["status"] == "ok"
                )
                for label in ["all_supported", "contradicted", "not_established"]
            },
        }
    return metrics


def markdown(metrics: dict, metadata: dict) -> str:
    specification = Study.named(metadata.get("study", {}).get("name", "pilot"))
    if specification.name == "confidence-mechanism":
        return confidence.markdown(metrics, metadata)
    if specification.name == "cross-task-confidence":
        return confidence.cross_task_markdown(metrics, metadata)
    confirmation = specification.name == "halu-confirmation"
    reflection = specification.name.startswith("reflection-")
    held_out = confirmation or specification.name == "reflection-confirmation"
    lines = [
        "# 原生 Decision 模型概率反馈：本地独立确认"
        if confirmation
        else "# 原生 Decision 模型概率反馈：本地探索性 Pilot",
        "",
        f"- 实现提交：`{metadata['git_sha']}`；源码 SHA256：`{metadata['source_sha256']}`。",
        f"- 数据 SHA256：`{metadata['dataset']['subset_sha256']}`。",
        f"- 样本：{metadata['dataset']['samples']}；"
        f"独立源题组：{metadata['dataset']['independent_groups']}。",
        f"- 本轮网络调用尝试：{metadata['network_attempts']}；缓存命中：{metadata['cache_hits']}。",
        "- 本轮源题与所有既有实验隔离；仅主比较事前固定，其余结果为诊断。"
        if specification.name == "reflection-confirmation"
        else "- 本轮源题与开发 pilot 隔离；仅主比较事前固定，其余结果为诊断。"
        if held_out
        else "- 此结果是开发集探索，不是独立盲测，不证明通用推理能力或显著优越性。",
        "",
        "## 方法",
        "",
        "三个模型先独立判断，仅 Luna 参考另两模型复判；专家身份匿名，顺序固定随机化。"
        if confirmation or reflection
        else "三个模型先独立判断，再各自参考另外两个模型的初始结果。专家身份匿名，顺序固定随机化。",
        "State 反思与其类别消融使用相同指令；仅专家概率字段不同。所有提示均不包含金标。"
        if reflection
        else "概率反馈与仅类别反馈使用相同指令；仅概率字段不同。所有提示均不包含金标。",
        "API 错误计入主准确率分母；Brier、NLL、ECE 仅对有效概率计算。",
        "Brier 为多类别平方误差之和。区间为 2,000 次源题聚类配对 bootstrap，未作多重检验校正。",
        "",
    ]
    if reflection:
        primary = metrics["reflection"]["primary"]
        lines[0] = "# 反思 Prompt 与 State 优化：" + (
            "独立源题验证" if specification.name == "reflection-confirmation" else "旧样本开发试验"
        )
        lines.extend(
            [
                "## 反思方法与固定主比较",
                "",
                "Prompt 条件只改 instructions；State 条件再显式附上自身初稿与事实核查计划。",
                "Audit 条件先进行不见初稿与专家的三类证据核查，再把真实诊断放入复判 state。",
                "证据核查为辅助三类决策，不套用二类金标计算其准确率；不返回文字推理链。",
                "主比较为 State 反思 vs 旧概率反馈；旧样本阶段仅探索，独立新源题阶段才用于确认。",
                f"- Accuracy Δ：{primary['accuracy_delta'] * 100:+.2f} 个百分点。",
                f"- 双侧源题置换 p：{primary['randomization']['p_two_sided']:.6f}。",
                "- 其他消融仅描述性诊断；不根据新集合结果更换主比较。",
                "",
            ]
        )
    if confirmation:
        primary = metrics["confirmation"]["primary"]
        test = primary["randomization"]
        lines.extend(
            [
                "## 事前固定主比较",
                "",
                "概率反馈 vs 相同指令的类别反馈；双侧 α=0.05，源题级配对符号置换检验。",
                f"- Accuracy Δ：{primary['accuracy_delta'] * 100:+.2f} 个百分点。",
                f"- 双侧 p：{test['p_two_sided']:.6f}；方法：`{test['method']}`；"
                f"非零源题：{test['nonzero_source_groups']}。",
                "- 检验假设源题级两条件在零假设下可交换；不能替代重复调用稳定性或人工标签审核。",
                "- 负对照在每个专家的预测类别内置换概率向量，排除同源题 donor，"
                "保留原类别与概率边际分布。",
                "- 三种复判条件按固定种子交错调用，降低整轮先后次序的混淆。",
                "- 只有一轮固定置换，不能把负对照的偶然变化当作普遍机制结论。",
                "",
            ]
        )
    for task, values in metrics["tasks"].items():
        lines.extend(
            [
                f"## {task}",
                "",
                "| 模型 | 方法 | 有效/总数 | Accuracy | Brier | NLL | ECE |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for model, methods in values["models"].items():
            for method in specification.methods_for(model):
                result = methods[method]
                numbers = [
                    f"{result[name]:.4f}" if result[name] is not None else "N/A"
                    for name in ["brier", "log_loss", "ece_10"]
                ]
                lines.append(
                    f"| {model} | {method} | {result['valid']}/{result['samples']} | "
                    f"{result['accuracy']:.1%} | {' | '.join(numbers)} |"
                )
        lines.extend(
            [
                "",
                "### 纠错与改错",
                "",
                "| 模型 | 比较 | Accuracy Δ（百分点） | 95% 聚类区间 | 纠错 | 改错 |",
                "|---|---|---:|---|---:|---:|",
            ]
        )
        for model, methods in values["models"].items():
            if model not in specification.reviewers:
                continue
            if reflection:
                comparisons = list(metrics["reflection"]["comparisons"].items())
                comparisons.append(
                    ("State vs 独立", methods["reflection_state"]["paired_vs_baseline"])
                )
                comparisons.append(
                    ("Audit vs 独立", methods["audit_reflection"]["paired_vs_baseline"])
                )
            else:
                comparisons = [
                    ("概率 vs 独立", methods["probability_feedback"]["paired_vs_baseline"]),
                    ("类别 vs 独立", methods["label_feedback"]["paired_vs_baseline"]),
                    ("概率 vs 类别", methods["probability_vs_labels"]),
                ]
            if confirmation:
                comparisons.append(
                    ("概率 vs 打乱", metrics["confirmation"]["probability_vs_shuffled"])
                )
            for name, comparison in comparisons:
                lower, upper = comparison["cluster_bootstrap_95"]
                lines.append(
                    f"| {model} | {name} | {comparison['accuracy_delta'] * 100:+.2f} | "
                    f"[{lower * 100:+.2f}, {upper * 100:+.2f}] | "
                    f"{comparison['corrected']} | {comparison['harmed']} |"
                )
        lines.extend(["", "### 不增加调用的概率平均", ""])
        for name, result in values["probability_average"].items():
            lines.append(
                f"- `{name}`：{result['accuracy']:.1%}"
                f"（{result['valid']}/{result['samples']} 有效）。"
            )
        lines.append("")
    lines.extend(
        [
            "## 用量与限制",
            "",
            f"- 已报告输入量对应的输入费用：{metadata['reported_input_cost_cny']:.6f} CNY "
            f"+ {metadata['reported_input_cost_usd']:.6f} USD。",
            f"- 未返回输入用量的有效响应数：{metadata['missing_usage_records']}。",
            "- 本轮按请求 UTF-8 字节数预留的输入预算："
            f"{metadata['reserved_input_cost_cny']:.6f} CNY。",
            "- 字节预算只是保守输入估计，不是账单上限；"
            "未计可能的输出、隐藏推理、额外网关费用或失败请求费用。",
            "- 托管别名不等于公开模型身份；返回的 model 字段也不能保证底座修订固定。",
            "- TREC 训练数据可能来自镜像；HaluEval 负例由模型生成，"
            "每源题两种答案必须一起保留或隔离。",
            "- 没有训练 Stacking、等费用预算集成、重复运行稳定性验证或独立人工标签审核。",
            "- 独立源题验证也不证明公开底座身份、新颖性或通用推理收益。"
            if confirmation
            else "- 尚未进行逐条人工标签审核或独立测试集验证。",
            "",
        ]
    )
    return "\n".join(lines)
