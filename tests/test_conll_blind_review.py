"""Checks that the annotation packet is balanced and hides existing labels."""

import csv
import json

import pytest

from sparc.config import MODELS
from sparc.conll_study.analyze_blind_review import analyze
from sparc.conll_study.blind_review import select_pairs, write_packet


def _fixture() -> tuple[list[dict], dict]:
    samples = []
    tags = {}
    for domain in ("news", "wiki"):
        for index in range(3):
            group = f"{domain}:{index}"
            tags[group] = {"domain": domain}
            for direction in (0, 1):
                samples.append(
                    {
                        "id": f"{group}:{direction}",
                        "group_id": group,
                        "state": {
                            "premise": f"Premise {group} {direction}",
                            "hypothesis": f"Hypothesis {group} {direction}",
                        },
                        "gold": "entailment" if direction == 0 else "neutral",
                        "options": {
                            label: label for label in ("entailment", "neutral", "contradiction")
                        },
                    }
                )
    return samples, tags


def test_blind_packet_is_balanced_deterministic_and_separate_from_key(tmp_path) -> None:
    samples, tags = _fixture()
    selected = select_pairs(samples, tags, seed=7, per_domain=2)
    assert selected == select_pairs(list(reversed(samples)), tags, seed=7, per_domain=2)
    assert sorted(tags[group]["domain"] for group, _ in selected) == [
        "news",
        "news",
        "wiki",
        "wiki",
    ]

    output = tmp_path / "review"
    metadata = write_packet(samples, tags, output, seed=7, per_domain=2)
    assert metadata["source_pairs"] == 4
    assert metadata["directed_examples"] == 8
    with (output / "annotator_a.tsv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert len(rows) == 8
    assert "gold" not in rows[0]
    assert "model" not in rows[0]
    assert all(row["annotated_label"] == "" for row in rows)
    assert (output / "annotator_a.tsv").read_bytes() == (output / "annotator_b.tsv").read_bytes()
    assert (output / "annotator_a.tsv").read_bytes() == (output / "adjudicator.tsv").read_bytes()
    key = [json.loads(line) for line in (output / "sealed_key.jsonl").read_text().splitlines()]
    assert len(key) == 4
    assert {direction["original_gold"] for item in key for direction in item["directions"]} == {
        "entailment",
        "neutral",
    }
    assert (output / "sealed_key.jsonl").stat().st_mode & 0o077 == 0
    with pytest.raises(ValueError, match="new directory"):
        write_packet(samples, tags, output, seed=7, per_domain=2)


def test_insufficient_or_incomplete_domain_is_rejected() -> None:
    samples, tags = _fixture()
    with pytest.raises(ValueError, match="fewer than"):
        select_pairs(samples, tags, seed=7, per_domain=4)
    with pytest.raises(ValueError, match="two unique directions"):
        select_pairs(samples[:-1], tags, seed=7, per_domain=1)


def _fill(path, labels, disputed=None) -> None:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fields, rows = reader.fieldnames, list(reader)
    for row in rows:
        key = (row["review_id"], row["direction"])
        if path.name == "adjudicator.tsv":
            row["annotated_label"] = labels[key] if key == disputed else ""
        else:
            row["annotated_label"] = labels[key]
            row["confidence_1_to_3"] = "2"
            row["ambiguity_yes_no"] = "yes" if key == disputed else "no"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def test_review_analysis_requires_adjudication_and_keeps_same_pair_comparison(tmp_path) -> None:
    samples, tags = _fixture()
    packet = tmp_path / "review"
    write_packet(samples, tags, packet, seed=7, per_domain=1)
    key = [json.loads(line) for line in (packet / "sealed_key.jsonl").read_text().splitlines()]
    selected = {row["sample_id"] for item in key for row in item["directions"]}
    gold = {sample["id"]: sample["gold"] for sample in samples}
    row_labels = {
        (item["review_id"], str(row["direction"])): gold[row["sample_id"]]
        for item in key
        for row in item["directions"]
    }
    disputed = (key[0]["review_id"], "1")
    revised = {**row_labels, disputed: "neutral"}
    _fill(packet / "annotator_a.tsv", row_labels, disputed)
    _fill(packet / "annotator_b.tsv", revised, disputed)
    with pytest.raises(ValueError, match="lacks adjudication"):
        analyze(samples, [], packet, draws=0)
    _fill(packet / "adjudicator.tsv", revised, disputed)

    records = []
    for sample in samples:
        if sample["id"] not in selected:
            continue
        for model in MODELS[:2]:
            records.append(
                {
                    "sample_id": sample["id"],
                    "model": model,
                    "method": "baseline",
                    "replicate": 1,
                    "status": "ok",
                    "choice": sample["gold"],
                    "probabilities": {
                        label: 0.8 if label == sample["gold"] else 0.1
                        for label in sample["options"]
                    },
                }
            )
        feedback_label = (
            "neutral" if sample["id"] == key[0]["directions"][0]["sample_id"] else sample["gold"]
        )
        records.append(
            {
                "sample_id": sample["id"],
                "model": MODELS[-1],
                "method": "probability_feedback",
                "replicate": 1,
                "status": "ok",
                "choice": feedback_label,
                "probabilities": {
                    label: 0.8 if label == feedback_label else 0.1 for label in sample["options"]
                },
            }
        )
    result = analyze(samples, records, packet, draws=0)
    assert result["selected_pairs"] == 2
    assert result["same_complete_pairs"] == 2
    assert result["rows_needing_adjudication"] == 1
    assert result["resolved_rows_with_changed_gold"] == 1
    assert result["original_gold_brier_delta"] > result["adjudicated_gold_brier_delta"]
    assert result["annotator_exact_agreement"] == 0.75

    _fill(packet / "adjudicator.tsv", {**revised, disputed: "unresolved"}, disputed)
    unresolved = analyze(samples, records, packet, draws=0)
    assert unresolved["unresolved_rows"] == 1
    assert unresolved["same_complete_pairs"] == 1
    _fill(packet / "adjudicator.tsv", revised, disputed)
    records[-1]["status"] = "error"
    missing_model = analyze(samples, records, packet, draws=0)
    assert missing_model["same_complete_pairs"] == 1

    with (packet / "annotator_a.tsv").open("a", encoding="utf-8") as handle:
        handle.write("R9999\t1\tx\ty\tentailment\t2\tno\t\n")
    with pytest.raises(ValueError, match="Unknown or duplicate"):
        analyze(samples, records, packet, draws=0)
