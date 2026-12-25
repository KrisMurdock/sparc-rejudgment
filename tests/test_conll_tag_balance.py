"""Checks descriptive tag comparison support and composition effects."""

import pytest

from sparc.conll_study.tag_balance import balance


def _row(domain: str, gold: str, tagged: bool, delta: float) -> dict:
    return {
        "domain": domain,
        "gold_pattern": gold,
        "tags": {"Knowledge": ["commonsense"] if tagged else []},
        "brier_delta": delta,
    }


def test_standardization_removes_domain_composition_gap() -> None:
    rows = (
        [_row("news", "entailment/neutral", True, 1.0)] * 15
        + [_row("news", "entailment/neutral", False, 1.0)] * 5
        + [_row("wiki", "neutral/neutral", True, 0.0)] * 5
        + [_row("wiki", "neutral/neutral", False, 0.0)] * 15
    )
    result = balance(rows, "Knowledge")
    assert result["tagged_mean_brier_delta"] == pytest.approx(0.75)
    assert result["untagged_mean_brier_delta"] == pytest.approx(0.25)
    assert result["standardized_tag_minus_untagged"] == pytest.approx(0.0)
    assert result["shared_strata_pairs"] == 40


def test_sparse_strata_are_excluded_and_reported() -> None:
    rows = [_row("news", "entailment/neutral", True, 1.0)] * 5
    rows += [_row("news", "entailment/neutral", False, 0.0)] * 5
    rows += [_row("wiki", "neutral/neutral", True, 1.0)] * 4
    rows += [_row("wiki", "neutral/neutral", False, 0.0)] * 6
    result = balance(rows, "Knowledge")
    assert result["standardized_tag_minus_untagged"] == pytest.approx(1.0)
    assert result["shared_strata_pairs"] == 10
    assert result["excluded_pairs"] == 10
    with pytest.raises(ValueError, match="positive"):
        balance(rows, "Knowledge", min_per_cell=0)
