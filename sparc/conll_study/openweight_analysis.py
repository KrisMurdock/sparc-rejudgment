"""Pair-clustered analysis of a frozen, possibly incomplete fixed-peer run."""

from sparc.conll_metrics import _paired
from sparc.repeated_metrics import averaged, normalized_observation, score

from .openweight_fixed_peer import CANDIDATE_MODELS, PEER_SETS, SEED, select_pairs


def analyze(
    samples: list[dict],
    old_records: list[dict],
    plan: list[dict],
    finished: dict,
    draws=20000,
    candidate_models=CANDIDATE_MODELS,
):
    if draws < 0:
        raise ValueError("Bootstrap draws must be nonnegative")
    old = {
        (row["sample_id"], row["model"]): row
        for row in old_records
        if row["method"] == "baseline" and row["replicate"] == 1
    }
    selected, all_groups, selection_hash = select_pairs(samples, old)
    groups = {group_id: all_groups[group_id] for group_id in selected}
    indexed = {}
    for index, row in enumerate(plan):
        event = finished.get(index, {})
        result = event.get("result", {}) if event.get("status") == "ok" else {}
        if result and event.get("request_sha256") != row["request_sha256"]:
            raise ValueError("Finished response is bound to another request")
        identity = (row["sample_id"], row["model"], row["condition"], row["peer_set"])
        if identity in indexed:
            raise ValueError("Duplicate planned condition")
        indexed[identity] = {
            "status": "ok" if result else "error",
            "choice": result.get("choice"),
            "probabilities": result.get("probabilities"),
        }
    report = {
        "study": "conll-openweight-fixedpeer",
        "selection_sha256": selection_hash,
        "planned_pairs": len(groups),
        "planned_calls": len(plan),
        "completed_calls": sum(event.get("status") == "ok" for event in finished.values()),
        "missing_or_failed_calls": len(plan)
        - sum(event.get("status") == "ok" for event in finished.values()),
        "bootstrap_draws": draws,
        "inference_status": (
            "full_coverage_exploratory"
            if len(finished) == len(plan)
            and all(row.get("status") == "ok" for row in finished.values())
            else "incomplete_exploratory"
        ),
        "reviewers": {},
    }
    for model in candidate_models:
        first = {
            sample["id"]: normalized_observation(
                sample, indexed[(sample["id"], model, "baseline", None)]
            )
            for group in groups.values()
            for sample in group
        }
        repeat = {
            sample["id"]: normalized_observation(
                sample, indexed[(sample["id"], model, "independent_repeat", None)]
            )
            for group in groups.values()
            for sample in group
        }
        reviewer = {
            "first_brier": score(list(first.values()))["brier"],
            "repeat_brier": score(list(repeat.values()))["brier"],
            "repeat_minus_first": _paired(groups, first, repeat, SEED, draws),
            "peer_sets": {},
        }
        for peer_set, peers in PEER_SETS.items():
            pool, label, probability = {}, {}, {}
            for group in groups.values():
                for sample in group:
                    identity = sample["id"]
                    pool[identity] = normalized_observation(
                        sample, averaged(sample, [old[(identity, peer)] for peer in peers])
                    )
                    label[identity] = normalized_observation(
                        sample, indexed[(identity, model, "label_feedback", peer_set)]
                    )
                    probability[identity] = normalized_observation(
                        sample, indexed[(identity, model, "probability_feedback", peer_set)]
                    )
            reviewer["peer_sets"][peer_set] = {
                "peer_pool_brier": score(list(pool.values()))["brier"],
                "label_brier": score(list(label.values()))["brier"],
                "probability_brier": score(list(probability.values()))["brier"],
                "probability_minus_pool": _paired(groups, pool, probability, SEED + 1, draws),
                "probability_minus_repeat": _paired(groups, repeat, probability, SEED + 2, draws),
                "label_minus_probability": _paired(groups, probability, label, SEED + 3, draws),
            }
        report["reviewers"][model] = reviewer
    return report
