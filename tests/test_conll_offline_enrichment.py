"""Checks that exploratory comparisons retain pair units and valid coverage."""

import pytest

from sparc.config import MODELS
from sparc.conll_study.offline_enrichment import _average, _paired, summarize

LABELS = ("entailment", "neutral", "contradiction")


def _sample(group: str, direction: int, gold: str) -> dict:
    return {
        "id": f"{group}:{direction}",
        "group_id": group,
        "gold": gold,
        "options": {label: label for label in LABELS},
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
        "probabilities": {label: 0.8 if label == choice else 0.1 for label in LABELS},
    }


def test_pair_mean_and_missing_direction() -> None:
    samples = [
        _sample("a", 0, "entailment"),
        _sample("a", 1, "neutral"),
        _sample("b", 0, "entailment"),
        _sample("b", 1, "neutral"),
    ]
    before = {sample["id"]: {"valid": True, "brier": 0.2, "correct": True} for sample in samples}
    after = {
        sample["id"]: {"valid": True, "brier": brier, "correct": correct}
        for sample, brier, correct in zip(samples, (0.4, 0.6, 0.1, 0.1), (0, 0, 1, 1))
    }
    result = _paired(samples, before, after, 42, require_full_pairs=True)
    assert result["pairs"] == 2
    assert result["directed_examples"] == 4
    assert result["brier_delta"] == pytest.approx(0.1)
    assert result["accuracy_delta"] == -0.5

    after[samples[1]["id"]]["valid"] = False
    complete = _paired(samples, before, after, 42, require_full_pairs=True)
    assert complete["pairs"] == 1
    assert complete["directed_examples"] == 2
    assert complete["brier_delta"] == pytest.approx(-0.1)
    partial = _paired(samples, before, after, 42)
    assert partial["pairs"] == 2
    assert partial["directed_examples"] == 3


def test_equal_average_and_role_strata() -> None:
    samples = [_sample("a", 0, "entailment"), _sample("a", 1, "neutral")]
    choices = {
        MODELS[0]: ("entailment", "neutral"),
        MODELS[1]: ("neutral", "neutral"),
        MODELS[2]: ("entailment", "entailment"),
    }
    records = [
        _record(sample, model, "baseline", choices[model][direction], replicate)
        for direction, sample in enumerate(samples)
        for model in MODELS
        for replicate in (1, 2)
    ]
    records.extend(
        _record(sample, model, "probability_feedback", choices[model][direction])
        for direction, sample in enumerate(samples)
        for model in MODELS
    )
    result = summarize(samples, records, draws=0)["reviewers"][MODELS[2]]
    assert result["complete_primary_pairs"] == 1
    assert result["comparisons"]["peer_average"]["directed_examples"] == 2
    parts = result["same_pair_decomposition"]
    assert all(part["pairs"] == 1 for part in parts.values())
    assert parts["feedback_minus_peer_average"]["brier_delta"] == pytest.approx(
        parts["repeat_minus_peer_average"]["brier_delta"]
        + parts["feedback_minus_repeat"]["brier_delta"]
    )
    assert (
        result["strata"]["agreement"]["agree"]["feedback_minus_peer_average"]["directed_examples"]
        == 1
    )
    assert (
        result["strata"]["agreement"]["disagree"]["feedback_minus_peer_average"][
            "directed_examples"
        ]
        == 1
    )
    assert (
        result["strata"]["correct_peers"]["1"]["feedback_minus_peer_average"]["directed_examples"]
        == 1
    )
    assert (
        result["strata"]["correct_peers"]["2"]["feedback_minus_peer_average"]["directed_examples"]
        == 1
    )
    averaged = _average(samples[0], [records[0], records[2]])
    assert averaged["probabilities"]["entailment"] == pytest.approx(0.45)

    with pytest.raises(ValueError, match="duplicate"):
        summarize(samples, [*records, records[0]], draws=0)


def test_decomposition_uses_one_shared_complete_pair_set() -> None:
    samples = [
        _sample(group, direction, "entailment")
        for group in ("a", "b")
        for direction in (0, 1)
    ]
    records = [
        _record(sample, model, method, "entailment", replicate)
        for sample in samples
        for model in MODELS
        for method, replicate in (("baseline", 1), ("baseline", 2), ("probability_feedback", 1))
    ]
    missing = next(
        row
        for row in records
        if row["sample_id"] == "b:0"
        and row["model"] == MODELS[-1]
        and row["method"] == "baseline"
        and row["replicate"] == 2
    )
    missing["status"] = "error"
    result = summarize(samples, records, draws=0)["reviewers"][MODELS[-1]]
    assert result["complete_primary_pairs"] == 2
    assert all(part["pairs"] == 1 for part in result["same_pair_decomposition"].values())
