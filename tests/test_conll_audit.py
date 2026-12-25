"""Request-control audit rejects false repeats and prompt drift."""

import copy
import hashlib

import pytest

from sparc.client import canonical
from sparc.config import MODELS
from sparc.conll_study.audit_run import audit


def _sample() -> dict:
    return {
        "id": "one",
        "group_id": "pair",
        "options": {"entailment": "yes", "neutral": "unknown", "contradiction": "no"},
    }


def _record(method: str, replicate: int, namespace: str, request: dict) -> dict:
    return {
        "sample_id": "one",
        "model": MODELS[-1],
        "method": method,
        "replicate": replicate,
        "status": "ok",
        "choice": "entailment",
        "probabilities": {"entailment": 0.8, "neutral": 0.1, "contradiction": 0.1},
        "request_sha256": hashlib.sha256(canonical(request)).hexdigest(),
        "response_sha256": f"response-{replicate}",
        "cache_namespace": namespace,
        "request": request,
        "metadata": {"latency_seconds": 1.0},
    }


def test_audit_checks_fresh_repeat_and_only_probability_field_difference() -> None:
    baseline = {"state": {"sample": {"premise": "A", "hypothesis": "B"}}}
    label_request = {"state": {"expert_assessments": [{"expert": "expert_1", "choice": "neutral"}]}}
    probability_request = copy.deepcopy(label_request)
    probability_request["state"]["expert_assessments"][0]["probabilities"] = {
        "neutral": 0.8,
        "entailment": 0.1,
        "contradiction": 0.1,
    }
    rows = [
        _record("baseline", 1, "replicate-1", baseline),
        _record("baseline", 2, "replicate-2", baseline),
        _record("label_feedback", 1, "replicate-1", label_request),
        _record("probability_feedback", 1, "replicate-1", probability_request),
    ]
    result = audit([_sample()], rows)["reviewers"][MODELS[-1]]
    assert result["independent_repeat"]["paired_valid"] == 1
    assert result["independent_repeat"]["choice_flips"] == 0
    assert result["feedback_request_control"]["only_probability_fields_differ"] == 1

    changed_repeat = copy.deepcopy(rows)
    changed_repeat[1]["request"] = {"state": {"sample": "changed"}}
    changed_repeat[1]["request_sha256"] = hashlib.sha256(
        canonical(changed_repeat[1]["request"])
    ).hexdigest()
    with pytest.raises(ValueError, match="changed baseline request"):
        audit([_sample()], changed_repeat)

    changed_feedback = copy.deepcopy(rows)
    changed_feedback[3]["request"]["state"]["extra_instruction"] = "changed"
    changed_feedback[3]["request_sha256"] = hashlib.sha256(
        canonical(changed_feedback[3]["request"])
    ).hexdigest()
    with pytest.raises(ValueError, match="differ beyond"):
        audit([_sample()], changed_feedback)

    corrupted_hash = copy.deepcopy(rows)
    corrupted_hash[0]["request_sha256"] = "incorrect"
    with pytest.raises(ValueError, match="hash differs"):
        audit([_sample()], corrupted_hash)
