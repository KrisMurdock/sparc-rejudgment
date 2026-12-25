"""Synthetic checks for joint outcomes of directional entailment pairs."""

from sparc.config import MODELS
from sparc.conll_study.paired_directions import summarize


def _sample(group: str, gold: str) -> dict:
    return {
        "id": f"{group}:{gold}",
        "group_id": group,
        "task": "anli_nli",
        "gold": gold,
        "options": {label: label for label in ("entailment", "neutral", "contradiction")},
    }


def _record(sample: dict, model: str, method: str, choice: str, replicate: int = 1) -> dict:
    return {
        "schema_version": 2,
        "sample_id": sample["id"],
        "group_id": sample["group_id"],
        "model": model,
        "method": method,
        "replicate": replicate,
        "status": "ok",
        "choice": choice,
        "probabilities": {label: 0.8 if label == choice else 0.1 for label in sample["options"]},
    }


def test_asymmetric_joint_outcomes_and_missing_direction() -> None:
    samples = [_sample(group, gold) for group in ("a", "b") for gold in ("entailment", "neutral")]
    records = [
        _record(sample, model, "baseline", sample["gold"]) for sample in samples for model in MODELS
    ]
    records.extend(
        _record(sample, MODELS[-1], "probability_feedback", "neutral") for sample in samples[:2]
    )
    records.extend(
        _record(sample, MODELS[-1], "probability_feedback", sample["gold"])
        for sample in samples[2:]
    )
    result = summarize(samples, records)
    luna = result["reviewers"][MODELS[-1]]
    assert result["planned_asymmetric_pairs"] == 2
    assert luna["methods"]["peer_average"]["both_correct"] == 2
    assert luna["methods"]["probability_feedback"]["both_correct"] == 1
    assert luna["methods"]["probability_feedback"]["predicted_patterns"] == {
        "entailment/neutral": 1,
        "neutral/neutral": 1,
    }
    assert luna["peer_average_to_probability_feedback"] == {
        "complete_pairs": 2,
        "both_to_not_both": 1,
        "not_both_to_both": 0,
    }

    records.pop()
    incomplete = summarize(samples, records)["reviewers"][MODELS[-1]]
    assert incomplete["methods"]["probability_feedback"]["complete_pairs"] == 1
    assert incomplete["peer_average_to_probability_feedback"]["complete_pairs"] == 1
