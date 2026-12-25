"""Pair-clustered analysis of the CoNLL linguistic diagnostic experiment."""

import random
from collections import Counter, defaultdict

from .config import MODELS
from .repeated_metrics import averaged, normalized_observation, percentile, score

CONDITIONS = (("baseline", 1), ("baseline", 2), ("label_feedback", 1), ("probability_feedback", 1))


def _index(samples: list[dict], records: list[dict]) -> dict:
    identities = {sample["id"]: sample for sample in samples}
    indexed = {}
    for row in records:
        sample = identities.get(row.get("sample_id"))
        key = (row.get("sample_id"), row.get("model"), row.get("method"), row.get("replicate"))
        if (
            sample is None
            or row.get("schema_version") != 2
            or row.get("group_id") != sample["group_id"]
            or row.get("task") != "anli_nli"
            or row.get("model") not in MODELS
            or (row.get("method"), row.get("replicate")) not in CONDITIONS
            or row.get("status") not in {"ok", "error"}
            or key in indexed
        ):
            raise ValueError("Invalid or duplicate CoNLL diagnostic record")
        indexed[key] = row
    return indexed


def _paired(groups: dict, before: dict, after: dict, seed: int, draws: int) -> dict:
    complete = []
    lower = upper = 0.0
    corrected = harmed = wrong_increased = 0
    for group in groups.values():
        differences = []
        for sample in group:
            identity = sample["id"]
            old, new = before[identity], after[identity]
            if old["valid"] and new["valid"]:
                differences.append(new["brier"] - old["brier"])
                lower += (new["brier"] - old["brier"]) / 2
                upper += (new["brier"] - old["brier"]) / 2
                corrected += not old["correct"] and new["correct"]
                harmed += old["correct"] and not new["correct"]
                wrong_increased += (
                    not new["correct"]
                    and new["choice"] == old["choice"]
                    and new["confidence"] > old["confidence"] + 1e-12
                )
            else:
                lower -= 1
                upper += 1
        if len(differences) == 2:
            complete.append(sum(differences) / 2)
    estimate = sum(complete) / len(complete) if complete else None
    interval = None
    if complete and draws:
        generator = random.Random(seed)
        values = sorted(
            sum(generator.choices(complete, k=len(complete))) / len(complete) for _ in range(draws)
        )
        interval = [percentile(values, 0.025), percentile(values, 0.975)]
    return {
        "paired_cluster_unit": "unordered_text_pair_with_both_directions",
        "planned_pairs": len(groups),
        "complete_pairs": len(complete),
        "brier_delta_complete_pairs": estimate,
        "bootstrap_95_interval": interval,
        "bootstrap_draws": draws,
        "all_planned_brier_missing_bounds": [lower / len(groups), upper / len(groups)],
        "corrected_responses": corrected,
        "harmed_responses": harmed,
        "unchanged_wrong_confidence_increased_responses": wrong_increased,
    }


def _linguistic_slices(groups: dict, tags_by_group: dict, before: dict, after: dict) -> dict:
    if not tags_by_group:
        return {}
    if set(tags_by_group) != set(groups):
        raise ValueError("Linguistic tags must cover exactly the selected source pairs")
    selections = defaultdict(dict)
    for group_id, group in groups.items():
        for family, tags in tags_by_group[group_id]["coarse"].items():
            if tags:
                selections[("coarse", family)][group_id] = group
            for tag in tags:
                selections[("fine", family + ": " + tag)][group_id] = group
    result = {}
    for (level, name), selected in sorted(selections.items()):
        if level == "fine" and len(selected) < 20:
            continue
        sample_ids = [sample["id"] for group in selected.values() for sample in group]
        old = score([before[identity] for identity in sample_ids])
        new = score([after[identity] for identity in sample_ids])
        result[f"{level}/{name}"] = {
            "source_pairs": len(selected),
            "directed_examples": len(sample_ids),
            "brier_difference": _paired(selected, before, after, 0, 0)[
                "brier_delta_complete_pairs"
            ],
            "accuracy_difference": new["accuracy"] - old["accuracy"],
            "peer_average_high_confidence_errors": old["high_confidence_errors"],
            "feedback_high_confidence_errors": new["high_confidence_errors"],
            "exploratory_overlapping_tags": True,
        }
    return result


def analyze(
    samples: list[dict],
    records: list[dict],
    seed: int,
    draws: int = 20000,
    tags_by_group: dict | None = None,
) -> dict:
    if not samples or len({sample["id"] for sample in samples}) != len(samples):
        raise ValueError("CoNLL diagnostic requires unique sample identities")
    groups = defaultdict(list)
    for sample in samples:
        groups[sample["group_id"]].append(sample)
    if any(len(group) != 2 for group in groups.values()):
        raise ValueError("CoNLL diagnostic requires complete direction pairs")
    indexed = _index(samples, records)
    result = {
        "schema_version": 1,
        "study": "conll-diagnostic",
        "planned_pairs": len(groups),
        "planned_directed_examples": len(samples),
        "planned_records": len(samples) * len(MODELS) * len(CONDITIONS),
        "observed_records": len(indexed),
        "primary_contrast": "Luna probability feedback minus equal-weight peer average Brier",
        "reviewers": {},
    }
    for model in MODELS:
        labels = tuple(samples[0]["options"])
        observed = {
            method: {}
            for method in (
                "peer_average",
                "baseline",
                "independent_repeat",
                "label_feedback",
                "probability_feedback",
            )
        }
        for sample in samples:
            identity = sample["id"]
            peers = [
                indexed.get((identity, peer, "baseline", 1), {"status": "error"})
                for peer in MODELS
                if peer != model
            ]
            raw = {
                "peer_average": averaged(sample, peers),
                "baseline": indexed.get((identity, model, "baseline", 1), {"status": "error"}),
                "independent_repeat": indexed.get(
                    (identity, model, "baseline", 2), {"status": "error"}
                ),
                "label_feedback": indexed.get(
                    (identity, model, "label_feedback", 1), {"status": "error"}
                ),
                "probability_feedback": indexed.get(
                    (identity, model, "probability_feedback", 1), {"status": "error"}
                ),
            }
            for method, record in raw.items():
                observed[method][identity] = normalized_observation(sample, record)
        scores = {method: score(list(values.values())) for method, values in observed.items()}
        comparisons = {
            "probability_feedback_minus_peer_average": _paired(
                groups,
                observed["peer_average"],
                observed["probability_feedback"],
                seed,
                draws if model == MODELS[-1] else min(draws, 2000),
            ),
            "probability_feedback_minus_independent_repeat": _paired(
                groups,
                observed["independent_repeat"],
                observed["probability_feedback"],
                seed + 1,
                min(draws, 2000),
            ),
            "probability_feedback_minus_label_feedback": _paired(
                groups,
                observed["label_feedback"],
                observed["probability_feedback"],
                seed + 2,
                min(draws, 2000),
            ),
        }
        confusions = {}
        for method in ("peer_average", "baseline", "probability_feedback"):
            counts = Counter(
                (sample["gold"], observed[method][sample["id"]].get("choice"))
                for sample in samples
                if observed[method][sample["id"]]["valid"]
            )
            confusions[method] = {
                gold: {choice: counts[(gold, choice)] for choice in labels} for gold in labels
            }
        result["reviewers"][model] = {
            "scores": scores,
            "comparisons": comparisons,
            "gold_confusions": confusions,
            "linguistic_slices": _linguistic_slices(
                groups,
                tags_by_group or {},
                observed["peer_average"],
                observed["probability_feedback"],
            ),
        }
    result["primary"] = result["reviewers"][MODELS[-1]]["comparisons"][
        "probability_feedback_minus_peer_average"
    ]
    return result


def markdown(metrics: dict) -> str:
    lines = [
        "# CoNLL linguistic diagnostic results",
        "",
        f"Source pairs: {metrics['planned_pairs']}; "
        f"directed examples: {metrics['planned_directed_examples']}; "
        f"records: {metrics['observed_records']}/{metrics['planned_records']}.",
        "Two directions are clustered as one source pair. All secondary contrasts are exploratory.",
        "",
    ]
    for model, detail in metrics["reviewers"].items():
        lines.extend(
            [
                f"## {model}",
                "",
                "| Method | Valid / planned | Correct | Brier | High-confidence errors |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for method, values in detail["scores"].items():
            lines.append(
                f"| {method} | {values['valid']}/{values['samples']} | {values['correct']} | "
                f"{values['brier']} | {values['high_confidence_errors']} |"
            )
        lines.append("")
        for name, value in detail["comparisons"].items():
            lines.append(
                f"- {name}: Brier difference {value['brier_delta_complete_pairs']}; "
                f"95% pair bootstrap {value['bootstrap_95_interval']}; "
                f"complete pairs {value['complete_pairs']}/{value['planned_pairs']}."
            )
        lines.append("")
        if model == MODELS[-1]:
            lines.extend(
                [
                    "Linguistic slices are descriptive, overlapping, and not confirmatory tests.",
                    "",
                    "| Tagged slice | Source pairs | Brier difference | Accuracy difference | "
                    "High-confidence errors (average / feedback) |",
                    "|---|---:|---:|---:|---:|",
                ]
            )
            for name, values in detail["linguistic_slices"].items():
                lines.append(
                    f"| {name} | {values['source_pairs']} | {values['brier_difference']} | "
                    f"{values['accuracy_difference']} | "
                    f"{values['peer_average_high_confidence_errors']} / "
                    f"{values['feedback_high_confidence_errors']} |"
                )
            lines.append("")
            for method, confusion in detail["gold_confusions"].items():
                lines.append(f"Gold-label confusion, {method}: `{confusion}`")
            lines.append("")
    return "\n".join(lines)
