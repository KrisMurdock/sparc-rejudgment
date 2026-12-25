"""Regression checks for exploratory probability and pair analyses."""

import math

import pytest

from sparc.config import MODELS
from sparc.conll_study.extended_analysis import (
    _brier,
    _calibration,
    _direction_counts,
    _distance,
    _pool,
    summarize_glue,
)

LABELS = ("entailment", "neutral", "contradiction")


def test_pooling_and_divergence_handle_zeros_without_gold_tuning() -> None:
    first = dict(zip(LABELS, (1.0, 0.0, 0.0)))
    second = dict(zip(LABELS, (0.0, 1.0, 0.0)))
    assert _pool([first, second], LABELS, "linear") == dict(zip(LABELS, (0.5, 0.5, 0.0)))
    assert _pool([first, second], LABELS, "vote") == dict(zip(LABELS, (0.5, 0.5, 0.0)))
    for kind in ("logop", "entropy_weighted", "temperature_0.7", "temperature_1.3"):
        probabilities = _pool([first, second], LABELS, kind)
        assert sum(probabilities.values()) == pytest.approx(1)
        assert all(math.isfinite(value) and value >= 0 for value in probabilities.values())
    distance = _distance(first, first, LABELS)
    assert distance == pytest.approx(
        {"l1": 0, "js_nats": 0, "kl_before_to_after_epsilon_1e-6_nats": 0}
    )
    assert _distance(first, second, LABELS)["l1"] == 2
    average = _pool([first, second], LABELS, "linear")
    individual_mean = (
        _brier(first, "entailment", LABELS) + _brier(second, "entailment", LABELS)
    ) / 2
    diversity_gain = sum((first[label] - second[label]) ** 2 for label in LABELS) / 4
    assert individual_mean - _brier(average, "entailment", LABELS) == pytest.approx(diversity_gain)


def test_multiclass_brier_bin_components_reconstruct_score() -> None:
    rows = [
        (dict(zip(LABELS, probabilities)), gold)
        for probabilities, gold in (
            ((0.81, 0.09, 0.10), "entailment"),
            ((0.83, 0.07, 0.10), "neutral"),
            ((0.10, 0.20, 0.70), "contradiction"),
        )
    ]
    score = _calibration(rows, LABELS)
    assert score["brier"] == pytest.approx(
        sum(_brier(vector, gold, LABELS) for vector, gold in rows) / len(rows)
    )
    assert score["brier"] == pytest.approx(
        score["binned_reliability"]
        - score["binned_resolution"]
        + score["uncertainty"]
        + score["within_bin_residual"]
    )
    assert abs(score["within_bin_residual"]) > 0
    assert sum(row["count"] for row in score["per_class_reliability_curve"]["entailment"]) == 3


def test_direction_analysis_counts_missing_pairs_and_transitions() -> None:
    pairs = {
        "a": [
            {"id": "a:0", "gold": "entailment", "options": LABELS},
            {"id": "a:1", "gold": "neutral", "options": LABELS},
        ],
        "b": [
            {"id": "b:0", "gold": "contradiction", "options": LABELS},
            {"id": "b:1", "gold": "contradiction", "options": LABELS},
        ],
    }
    e = dict(zip(LABELS, (1.0, 0.0, 0.0)))
    n = dict(zip(LABELS, (0.0, 1.0, 0.0)))
    c = dict(zip(LABELS, (0.0, 0.0, 1.0)))
    result = _direction_counts(
        pairs,
        {
            "baseline": {"a:0": e, "a:1": n, "b:0": c, "b:1": c},
            "independent_repeat": {"a:0": e, "a:1": n, "b:0": c, "b:1": c},
            "probability_feedback": {"a:0": n, "a:1": n, "b:0": c, "b:1": None},
        },
    )
    after = result["methods"]["probability_feedback"]
    assert after["complete_pairs"] == 1
    assert after["one_correct"] == 1
    assert after["predicted_symmetric"] == 1
    assert result["joint_correctness_transitions"]["baseline_to_probability_feedback"] == {
        "2_to_1": 1
    }


def test_exploratory_pool_deltas_use_both_directions() -> None:
    samples = [
        {"id": f"a:{direction}", "group_id": "a", "gold": gold, "options": LABELS}
        for direction, gold in enumerate(("entailment", "neutral"))
    ]
    records = []
    for sample in samples:
        for model in MODELS:
            for method, replicate in (
                ("baseline", 1),
                ("baseline", 2),
                ("label_feedback", 1),
                ("probability_feedback", 1),
            ):
                probabilities = dict(zip(LABELS, (0.8, 0.1, 0.1)))
                records.append(
                    {
                        "sample_id": sample["id"],
                        "model": model,
                        "method": method,
                        "replicate": replicate,
                        "status": "ok",
                        "choice": "entailment",
                        "probabilities": probabilities,
                        "metadata": {},
                        "usage": {},
                    }
                )
    records[-1]["status"] = "error"
    output = summarize_glue(samples, records)["models"][MODELS[-1]]
    assert output["feedback_minus_peer_pool"]["linear"]["complete_pairs"] == 0
    assert output["directions"]["methods"]["probability_feedback"].get("complete_pairs", 0) == 0
