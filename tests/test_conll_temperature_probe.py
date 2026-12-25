"""Pre-call assertions for the bounded GLUE numeric-field intervention."""

import copy
import hashlib

import pytest

from sparc.client import canonical
from sparc.conll_study.temperature_probe import (
    _temperature,
    _treated_request,
    _without_probabilities,
    analyze,
    prepare,
)

LABELS = ("entailment", "neutral", "contradiction")


def _request():
    return {
        "model": "azure/gpt-6-luna-decision",
        "state": {
            "sample": {"premise": "A", "hypothesis": "B"},
            "expert_assessments": [
                {
                    "expert": "expert_1",
                    "choice": "entailment",
                    "probabilities": dict(zip(LABELS, (0.8, 0.1, 0.1))),
                },
                {
                    "expert": "expert_2",
                    "choice": "neutral",
                    "probabilities": dict(zip(LABELS, (0.2, 0.7, 0.1))),
                },
            ],
        },
        "questions": {
            "result": {
                "type": "choice",
                "criteria": LABELS,
                "instructions": "Reassess the original sample.",
            }
        },
    }


def test_temperature_changes_only_numeric_peer_fields_and_keeps_labels() -> None:
    original = _request()
    for temperature in (0.5, 2.0):
        treated = _treated_request(original, temperature)
        assert _without_probabilities(treated) == _without_probabilities(original)
        assert treated != original
        for old, new in zip(
            original["state"]["expert_assessments"], treated["state"]["expert_assessments"]
        ):
            assert max(new["probabilities"], key=new["probabilities"].get) == old["choice"]
            assert sum(new["probabilities"].values()) == pytest.approx(1)
    assert original == _request()
    assert _temperature(dict(zip(LABELS, (1, 0, 0))), 2.0) == dict(zip(LABELS, (1, 0, 0)))


def test_prepare_selects_four_gold_patterns_without_outcome_filtering() -> None:
    patterns = (
        ("entailment", "entailment"),
        ("contradiction", "contradiction"),
        ("neutral", "neutral"),
        ("entailment", "neutral"),
    )
    samples, records = [], []
    models = ("aliyun/decision-model", "azure/Decision-1.1", "azure/gpt-6-luna-decision")
    for pattern in patterns:
        for pair_index in range(13):
            group = f"{pattern[0]}-{pattern[1]}-{pair_index}"
            for direction, gold in enumerate(pattern):
                identity = f"{group}:{direction}"
                samples.append({"id": identity, "group_id": group, "gold": gold, "options": LABELS})
                for model in models[:2]:
                    records.append(
                        {
                            "sample_id": identity,
                            "model": model,
                            "method": "baseline",
                            "replicate": 1,
                            "status": "ok",
                        }
                    )
                request = copy.deepcopy(_request())
                records.append(
                    {
                        "sample_id": identity,
                        "model": models[-1],
                        "method": "probability_feedback",
                        "replicate": 1,
                        "status": "ok",
                        "request": request,
                        "request_sha256": hashlib.sha256(canonical(request)).hexdigest(),
                    }
                )
    # Remove a completed peer from one pair: it must not be selected.
    missing = next(
        row
        for row in records
        if row["sample_id"] == "entailment-neutral-0:0" and row["model"] == models[0]
    )
    missing["status"] = "error"
    manifest, raw = prepare(samples, records, "frozen-ledger-sha")
    assert manifest["planned_requests"] == 192
    assert len(manifest["selected_pairs"]) == 48
    assert len(raw.splitlines()) == 192
    assert manifest["numerically_changed_requests"] == 192
    assert "entailment-neutral-0" not in manifest["selected_pairs"]
    assert hashlib.sha256(raw).hexdigest() == manifest["plan_sha256"]


def test_analysis_pairs_both_directions_and_contrasts_temperatures() -> None:
    samples = [
        {"id": f"a:{direction}", "group_id": "a", "gold": gold, "options": LABELS}
        for direction, gold in enumerate(("entailment", "neutral"))
    ]
    originals, plan, responses = [], [], []
    for sample in samples:
        gold = sample["gold"]
        others = [label for label in LABELS if label != gold]

        def vector(mass):
            return {gold: mass, others[0]: (1 - mass) / 2, others[1]: (1 - mass) / 2}

        originals.append(
            {
                "sample_id": sample["id"],
                "model": "azure/gpt-6-luna-decision",
                "method": "probability_feedback",
                "replicate": 1,
                "status": "ok",
                "choice": gold,
                "probabilities": vector(0.7),
            }
        )
        for temperature, mass in ((0.5, 0.9), (2.0, 0.6)):
            identity = {
                "sample_id": sample["id"],
                "group_id": "a",
                "temperature": temperature,
                "request_sha256": "frozen",
                "request": _request(),
            }
            plan.append(identity)
            responses.append(
                {**identity, "status": "ok", "choice": gold, "probabilities": vector(mass)}
            )
    output = analyze(samples, originals, plan, responses, draws=0)
    assert output["sharp_minus_soft"]["complete_pairs"] == 1
    assert output["sharp_minus_soft"]["brier_delta"] < 0
    assert output["sharp_minus_soft"]["mean_l1"] > 0
    assert output["temperatures"]["0.5"]["complete_pairs"] == 1

    responses[-1]["status"] = "error"
    partial = analyze(samples, originals, plan, responses, draws=0)
    assert partial["sharp_minus_soft"]["complete_pairs"] == 0
    assert partial["sharp_minus_soft"]["mean_l1"] is None
    assert partial["temperatures"]["2.0"]["all_planned_missing_bounds"] == [-2, 2]
