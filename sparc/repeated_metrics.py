import random
from collections import Counter, defaultdict

from .client import canonical, decode
from .config import MODELS
from .diagnostics import HIGH_CONFIDENCE, observation, summarize
from .study import REPEATED_METHODS, Study

REPLICATES = (1, 2)


def normalized_observation(sample: dict, record: dict) -> dict:
    if record.get("status") != "ok":
        return observation(sample, record)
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
    mass = sum(record["probabilities"].values())
    probabilities = {label: value / mass for label, value in record["probabilities"].items()}
    result = observation(sample, {**record, "probabilities": probabilities})
    result["probabilities"] = probabilities
    result["accuracy"] = int(result["correct"])
    result["high_confidence_error_rate"] = int(result["high_confidence_error"])
    result.update({"nll_" + floor: value for floor, value in result["nll"].items()})
    return result


def percentile(values: list[float], quantile: float) -> float:
    position = (len(values) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def paired_effect(samples, before, after, seed, draws=20000, confidence=0.975, metrics=("brier",)):
    complete = defaultdict(list)
    planned = Counter(sample["gold"] for sample in samples)
    lower, upper, valid_pairs = 0.0, 0.0, 0
    for sample in samples:
        differences = []
        for replicate in REPLICATES:
            original = before.get((sample["id"], replicate), {})
            current = after.get((sample["id"], replicate), {})
            if original.get("valid") and current.get("valid"):
                difference = current["brier"] - original["brier"]
                lower += difference / 2
                upper += difference / 2
                valid_pairs += 1
                differences.append({key: current[key] - original[key] for key in metrics})
            else:
                lower -= 1
                upper += 1
        if len(differences) == 2:
            complete[sample["gold"]].append(
                {key: sum(row[key] for row in differences) / 2 for key in metrics}
            )
    coverage = {label: len(complete[label]) for label in sorted(planned)}
    effects = {key: {"delta": None, "cluster_bootstrap_interval": None} for key in metrics}
    if all(coverage.values()):
        pools = [complete[label] for label in sorted(planned)]
        for key in metrics:
            effects[key]["delta"] = sum(
                sum(row[key] for row in pool) / len(pool) for pool in pools
            ) / len(pools)
        generator = random.Random(seed)
        bootstraps = {key: [] for key in metrics}
        for _ in range(draws):
            selected = [generator.choices(pool, k=len(pool)) for pool in pools]
            for key in metrics:
                bootstraps[key].append(
                    sum(sum(row[key] for row in pool) / len(pool) for pool in selected) / len(pools)
                )
        if draws:
            tail = (1 - confidence) / 2
            for key in metrics:
                values = sorted(bootstraps[key])
                effects[key]["cluster_bootstrap_interval"] = [
                    percentile(values, tail),
                    percentile(values, 1 - tail),
                ]
    return {
        "planned_source_groups": len(samples),
        "complete_source_groups": sum(coverage.values()),
        "paired_valid_replicates": valid_pairs,
        "complete_sources_by_class": coverage,
        "planned_sources_by_class": dict(planned),
        "confidence_level": confidence,
        "bootstrap_draws": draws,
        "bootstrap_unit": "source_text_with_both_replicates_stratified_by_gold_class",
        "effects": effects,
        "all_planned_brier_missing_bounds": [lower / len(samples), upper / len(samples)],
    }


def score(observed):
    result = summarize(observed)
    valid = [row for row in observed if row["valid"]]
    result["high_confidence_error_rate_bounds"] = [
        result["high_confidence_errors"] / len(observed),
        (result["high_confidence_errors"] + len(observed) - len(valid)) / len(observed),
    ]
    bins = defaultdict(list)
    for row in valid:
        bins[min(int(row["confidence"] * 10), 9)].append(row["confidence"] - row["correct"])
    result["ece_10"] = (
        sum(abs(sum(values)) for values in bins.values()) / len(valid) if valid else None
    )
    return result


def validate_records(samples, records):
    manifest = {
        "purpose": "repeated_pipeline_confirmation",
        "samples": len(samples),
        "independent_groups": len(samples),
        "task_counts": dict(Counter(sample["task"] for sample in samples)),
    }
    Study.named("repeated-pipeline").validate(samples, manifest)
    identities = {sample["id"]: sample for sample in samples}
    indexed = {}
    for row in records:
        sample = identities.get(row.get("sample_id"))
        if sample is None or row.get("schema_version") != 2:
            raise ValueError(
                "Repeated records require known source identities and schema version 2"
            )
        model, method = row.get("model"), row.get("method")
        if model not in MODELS or method not in Study.named("repeated-pipeline").methods_for(model):
            raise ValueError("Unexpected repeated model or condition")
        replicate = row.get("replicate")
        if isinstance(replicate, bool) or replicate not in REPLICATES:
            raise ValueError("Repeated records require replicate 1 or 2")
        if row.get("task") != sample["task"] or row.get("group_id") != sample["group_id"]:
            raise ValueError("Repeated source group or task does not match the sample")
        if row.get("status") not in {"ok", "error"}:
            raise ValueError("Repeated records require an explicit response status")
        identity = (sample["id"], replicate, model, method)
        if identity in indexed:
            raise ValueError("Duplicate repeated evaluation identity")
        indexed[identity] = row
    return indexed


def averaged(sample, peers, normalize=True):
    if any(row.get("status") != "ok" for row in peers):
        return {"status": "error"}
    distributions = []
    for row in peers:
        normalized_observation(sample, row)
        mass = sum(row["probabilities"].values()) if normalize else 1
        distributions.append(
            {label: row["probabilities"][label] / mass for label in sample["options"]}
        )
    probabilities = {
        label: sum(row[label] for row in distributions) / 2 for label in sample["options"]
    }
    return {
        "status": "ok",
        "choice": max(probabilities, key=probabilities.get),
        "probabilities": probabilities,
    }


def variability(samples, observed, raw):
    pairs = []
    complete, any_errors, unknown = 0, 0, 0
    for sample in samples:
        values = [observed[(sample["id"], replicate)] for replicate in REPLICATES]
        if any(row.get("high_confidence_error", False) for row in values):
            any_errors += 1
        elif not all(row["valid"] for row in values):
            unknown += 1
        if not all(row["valid"] for row in values):
            continue
        complete += 1
        pairs.append(
            {
                "flip": values[0]["choice"] != values[1]["choice"],
                "l1": sum(
                    abs(values[0]["probabilities"][label] - values[1]["probabilities"][label])
                    for label in sample["options"]
                ),
                "same_response": (
                    raw[(sample["id"], 1)].get("response_sha256")
                    == raw[(sample["id"], 2)].get("response_sha256")
                    if all(
                        raw[(sample["id"], replicate)].get("response_sha256")
                        for replicate in REPLICATES
                    )
                    else None
                ),
            }
        )
    known_hashes = [row["same_response"] for row in pairs if row["same_response"] is not None]
    variation = {
        "paired_source_groups": complete,
        "choice_flip_rate": sum(row["flip"] for row in pairs) / complete if complete else None,
        "mean_probability_l1": sum(row["l1"] for row in pairs) / complete if complete else None,
        "body_hash_paired_sources": len(known_hashes),
        "identical_response_body_hash_rate": sum(known_hashes) / len(known_hashes)
        if known_hashes
        else None,
        "estimand": "complete_pipeline_repeat_not_fixed_expert_reviewer_sampling",
    }
    risk = {
        "planned_sources": len(samples),
        "complete_sources": complete,
        "sources_with_observed_any_high_confidence_error": any_errors,
        "source_any_error_rate_bounds": [
            any_errors / len(samples),
            (any_errors + unknown) / len(samples),
        ],
        "zero_event_one_sided_95_upper": 1 - 0.05 ** (1 / complete)
        if complete and not any_errors and not unknown
        else None,
        "binomial_assumption": (
            "source_level_independent_identically_distributed_binary_events; "
            "not response-level or guaranteed for a balanced benchmark"
        ),
    }
    return variation, risk


def transitions(before, after):
    corrected, harmed, wrong_increased, valid = 0, 0, 0, 0
    for identity, current in after.items():
        original = before[identity]
        if not current["valid"] or not original["valid"]:
            continue
        valid += 1
        corrected += not original["correct"] and current["correct"]
        harmed += original["correct"] and not current["correct"]
        wrong_increased += (
            not current["correct"]
            and current["choice"] == original["choice"]
            and current["confidence"] > original["confidence"] + 1e-12
        )
    return {
        "paired_valid_responses": valid,
        "corrected": corrected,
        "harmed": harmed,
        "unchanged_wrong_confidence_increased": wrong_increased,
    }


def all_source_accuracy(samples, before, after, seed):
    values = {}
    for sample in samples:
        values[sample["id"]] = (
            sum(
                int(after[(sample["id"], replicate)].get("correct", False))
                - int(before[(sample["id"], replicate)].get("correct", False))
                for replicate in REPLICATES
            )
            / 2
        )
    pools = defaultdict(list)
    for sample in samples:
        pools[sample["gold"]].append(values[sample["id"]])
    generator = random.Random(seed)
    draws = sorted(
        sum(sum(generator.choices(pool, k=len(pool))) / len(pool) for pool in pools.values())
        / len(pools)
        for _ in range(2000)
    )
    return {
        "delta": sum(values.values()) / len(samples),
        "cluster_bootstrap_95": [percentile(draws, 0.025), percentile(draws, 0.975)],
        "planned_sources": len(samples),
        "failure_counted_incorrect": True,
    }


def analyze(samples, records, seed, bootstrap_draws=20000):
    indexed = validate_records(samples, records)
    result = {
        "schema_version": 2,
        "study": "repeated-pipeline",
        "replicates": 2,
        "planned_records": len(samples) * 12,
        "observed_records": len(records),
        "missing_records": len(samples) * 12 - len(records),
        "primary_family": "two_tasks_one_two_sided_brier_comparison_each_bonferroni_97.5pct",
        "tasks": {},
    }
    for task in sorted({sample["task"] for sample in samples}):
        selected = [sample for sample in samples if sample["task"] == task]
        names = ["baseline:" + model for model in MODELS] + ["peer_average", *REPEATED_METHODS]
        observed, raw, legacy = (
            {name: {} for name in names},
            {name: {} for name in names},
            {name: {} for name in names},
        )
        gold_strata, visible_strata = defaultdict(list), defaultdict(list)
        for sample in selected:
            for replicate in REPLICATES:
                identity = (sample["id"], replicate)
                peers = [
                    indexed.get((sample["id"], replicate, model, "baseline"), {})
                    for model in MODELS[:2]
                ]
                for name in names:
                    if name == "peer_average":
                        row = averaged(sample, peers)
                        raw_row = averaged(sample, peers, normalize=False)
                        row["response_sha256"] = None
                    else:
                        model, method = (
                            (name.removeprefix("baseline:"), "baseline")
                            if name.startswith("baseline:")
                            else (MODELS[-1], name)
                        )
                        row = indexed.get(
                            (sample["id"], replicate, model, method), {"status": "error"}
                        )
                        raw_row = row
                    raw[name][identity] = row
                    observed[name][identity] = normalized_observation(sample, row)
                    legacy[name][identity] = observation(sample, raw_row)
                if all(row.get("status") == "ok" for row in peers):
                    correct = sum(row["choice"] == sample["gold"] for row in peers)
                    agree = peers[0]["choice"] == peers[1]["choice"]
                    gold_stratum = (
                        "both_correct"
                        if correct == 2
                        else "one_correct"
                        if correct == 1
                        else "both_wrong_agree"
                        if agree
                        else "both_wrong_disagree"
                    )
                    mean = observed["peer_average"][identity]
                    visible = ("agree" if agree else "disagree") + (
                        "_mean_ge_0.9" if mean["confidence"] >= HIGH_CONFIDENCE else "_mean_lt_0.9"
                    )
                else:
                    gold_stratum = visible = "unavailable"
                gold_strata[gold_stratum].append(identity)
                visible_strata[visible].append(identity)
        scores = {name: score(list(values.values())) for name, values in observed.items()}
        primary = paired_effect(
            selected,
            observed["peer_average"],
            observed["probability_feedback"],
            seed,
            draws=bootstrap_draws,
        )
        primary["all_source_accuracy"] = all_source_accuracy(
            selected, observed["peer_average"], observed["probability_feedback"], seed
        )
        comparisons = {}
        pairs = (
            [(name, "peer_average") for name in REPEATED_METHODS]
            + [(name, "baseline:" + MODELS[-1]) for name in REPEATED_METHODS]
            + [
                ("reflection_state", "probability_feedback"),
                ("reflection_state", "reflection_labels"),
            ]
        )
        for after, before in pairs:
            effect = paired_effect(
                selected,
                observed[before],
                observed[after],
                seed,
                draws=min(2000, bootstrap_draws),
                confidence=0.95,
                metrics=(
                    "brier",
                    "accuracy",
                    "high_confidence_error_rate",
                    "nll_1e-15",
                    "nll_1e-06",
                    "nll_0.001",
                ),
            )
            effect.update(transitions(observed[before], observed[after]))
            effect["all_source_accuracy"] = all_source_accuracy(
                selected, observed[before], observed[after], seed
            )
            comparisons[after + "_minus_" + before] = effect
        variations, source_risks = {}, {}
        for name in names:
            variations[name], source_risks[name] = variability(selected, observed[name], raw[name])
            if name == "peer_average":
                variations[name]["identical_response_body_hash_rate"] = None

        def strata_summary(strata):
            return {
                name: {
                    "responses": len(identities),
                    "source_groups": len({identity[0] for identity in identities}),
                    "scores": {
                        method: score([values[identity] for identity in identities])
                        for method, values in observed.items()
                    },
                }
                for name, identities in sorted(strata.items())
            }

        result["tasks"][task] = {
            "source_groups": len(selected),
            "planned_responses_per_method": len(selected) * 2,
            "scores": scores,
            "primary": primary,
            "secondary_exploratory": comparisons,
            "per_replicate": {
                str(replicate): {
                    name: score([values[(sample["id"], replicate)] for sample in selected])
                    for name, values in observed.items()
                }
                for replicate in REPLICATES
            },
            "variability": variations,
            "source_any_high_confidence_error": source_risks,
            "observable_peer_strata_exploratory": strata_summary(visible_strata),
            "gold_visible_peer_strata_post_hoc_not_deployable": strata_summary(gold_strata),
            "raw_probability_score_sensitivity": {
                name: summarize(list(values.values())) for name, values in legacy.items()
            },
            "raw_primary_brier_delta": paired_effect(
                selected, legacy["peer_average"], legacy["probability_feedback"], seed, draws=0
            )["effects"]["brier"]["delta"],
        }
    return result


def markdown(metrics, metadata):
    lines = [
        "# 完整流水线重复验证",
        "",
        "两次响应按源题聚类，不当作两个独立题；主区间为两任务Bonferroni设置的近似97.5%bootstrap区间。",
        "失败保留Accuracy分母；proper score有效覆盖与最坏缺失界同时报告。",
        "",
        f"记录 {metrics['observed_records']}/{metrics['planned_records']}；"
        f"网络尝试 {metadata['network_attempts']}；缓存命中 {metadata['cache_hits']}。",
        f"执行版本 `{metadata['git_sha']}`；数据 `{metadata['dataset']['subset_sha256']}`。",
        "",
    ]
    for task, values in metrics["tasks"].items():
        lines += [
            f"## {task}",
            "",
            "| 方法 | 有效/计划 | 答对 | Accuracy | Brier | 高置信错误 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for name, value in values["scores"].items():
            brier = f"{value['brier']:.6f}" if value["brier"] is not None else "未定义"
            lines.append(
                f"| {name} | {value['valid']}/{value['samples']} | {value['correct']} | "
                f"{value['accuracy']:.4f} | {brier} | {value['high_confidence_errors']} |"
            )
        primary = values["primary"]
        lines += [
            "",
            f"主Brier差（原概率复判−专家平均）：{primary['effects']['brier']['delta']}，"
            f"区间 {primary['effects']['brier']['cluster_bootstrap_interval']}。",
            f"完整配对源题 {primary['complete_source_groups']}/{primary['planned_source_groups']}；"
            f"全部计划源题缺失界 {primary['all_planned_brier_missing_bounds']}。",
            "",
            "| 方法 | 两次完整源题 | 选择翻转率 | 概率L1距离 |",
            "|---|---:|---:|---:|",
        ]
        for name, value in values["variability"].items():
            lines.append(
                f"| {name} | {value['paired_source_groups']} | "
                f"{value['choice_flip_rate']} | {value['mean_probability_l1']} |"
            )
        lines.append("")
    lines += [
        "主比较、次要比较、每重复分数、无gold及事后gold分层详见metrics.json；不因有利次要量替换主量。",
        "本地CLI验证；部署后未验证，无部署URL。公开数据训练污染、平衡先验、标签与服务端版本未知仍是限制。",
    ]
    return "\n".join(lines) + "\n"
