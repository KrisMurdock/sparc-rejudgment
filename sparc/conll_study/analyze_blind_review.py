"""Analyze completed human GLUE label review without changing the frozen study."""

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from sparc.config import MODELS
from sparc.conll import load_run
from sparc.conll_study.blind_review import FIELDS
from sparc.repeated_metrics import averaged, normalized_observation, percentile

LABELS = {"entailment", "neutral", "contradiction"}


def _rows(path: Path, expected: dict, annotator: bool) -> dict:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames != list(FIELDS):
            raise ValueError(f"Unexpected review columns in {path.name}")
        rows = {}
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Malformed review row in {path.name}")
            key = (row["review_id"], row["direction"])
            if key not in expected or key in rows:
                raise ValueError(f"Unknown or duplicate review row in {path.name}")
            if (row["premise"], row["hypothesis"]) != expected[key]:
                raise ValueError(f"Review text differs from sealed selection in {path.name}")
            label = row["annotated_label"].strip().lower()
            ambiguity = row["ambiguity_yes_no"].strip().lower()
            confidence = row["confidence_1_to_3"].strip()
            if annotator and (
                label not in LABELS
                or ambiguity not in {"yes", "no"}
                or confidence not in {"1", "2", "3"}
            ):
                raise ValueError(f"Incomplete or invalid human annotation in {path.name}")
            if not annotator and label not in LABELS | {"", "unresolved"}:
                raise ValueError(f"Invalid adjudication label in {path.name}")
            rows[key] = {"label": label, "ambiguity": ambiguity}
    if set(rows) != set(expected):
        raise ValueError(f"Missing review rows in {path.name}")
    return rows


def _kappa(first: list[str], second: list[str]) -> float | None:
    observed = sum(a == b for a, b in zip(first, second)) / len(first)
    chance = sum(first.count(label) * second.count(label) for label in LABELS) / len(first) ** 2
    return (observed - chance) / (1 - chance) if chance < 1 else None


def _interval(values: list[float], seed: int, draws: int) -> list[float] | None:
    if not values or not draws:
        return None
    generator = random.Random(seed)
    means = sorted(
        sum(generator.choices(values, k=len(values))) / len(values) for _ in range(draws)
    )
    return [percentile(means, 0.025), percentile(means, 0.975)]


def analyze(
    samples: list[dict], records: list[dict], packet: Path, seed: int = 20261203, draws: int = 2000
) -> dict:
    if draws < 0:
        raise ValueError("Bootstrap draws must be nonnegative")
    by_id = {sample["id"]: sample for sample in samples}
    if len(by_id) != len(samples):
        raise ValueError("Dataset sample IDs must be unique")
    key_entries = [
        json.loads(line)
        for line in (packet / "sealed_key.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    if not key_entries:
        raise ValueError("Review selection is empty")
    selected = {}
    expected = {}
    selected_sample_ids = set()
    for entry in key_entries:
        review_id = entry["review_id"]
        if review_id in selected or len(entry["directions"]) != 2:
            raise ValueError("Duplicate or incomplete sealed review pair")
        selected[review_id] = entry
        for direction in entry["directions"]:
            sample = by_id.get(direction["sample_id"])
            row_key = (review_id, str(direction["direction"]))
            if (
                sample is None
                or row_key in expected
                or direction["sample_id"] in selected_sample_ids
                or sample["group_id"] != entry["group_id"]
                or sample["gold"] != direction["original_gold"]
            ):
                raise ValueError("Sealed review key differs from frozen dataset")
            selected_sample_ids.add(direction["sample_id"])
            expected[row_key] = (sample["state"]["premise"], sample["state"]["hypothesis"])
    if len(expected) != 2 * len(selected):
        raise ValueError("Sealed review directions are not unique")
    first = _rows(packet / "annotator_a.tsv", expected, True)
    second = _rows(packet / "annotator_b.tsv", expected, True)
    adjudicator = _rows(packet / "adjudicator.tsv", expected, False)

    first_labels, second_labels = [], []
    adjudicated = {}
    conflicts = unresolved = changed = 0
    by_domain = defaultdict(lambda: Counter())
    by_gold = defaultdict(lambda: Counter())
    for entry in key_entries:
        for direction in entry["directions"]:
            row_key = (entry["review_id"], str(direction["direction"]))
            a, b = first[row_key], second[row_key]
            first_labels.append(a["label"])
            second_labels.append(b["label"])
            needs_adjudication = a["label"] != b["label"] or "yes" in (
                a["ambiguity"],
                b["ambiguity"],
            )
            conflicts += needs_adjudication
            decision = adjudicator[row_key]["label"] if needs_adjudication else a["label"]
            if needs_adjudication and not decision:
                raise ValueError("Disputed or ambiguous row lacks adjudication")
            if decision == "unresolved":
                unresolved += 1
                continue
            adjudicated[direction["sample_id"]] = decision
            different = decision != direction["original_gold"]
            changed += different
            by_domain[entry["domain"]]["reviewed"] += 1
            by_domain[entry["domain"]]["changed"] += different
            by_gold[direction["original_gold"]]["reviewed"] += 1
            by_gold[direction["original_gold"]]["changed"] += different

    indexed = {}
    for record in records:
        identity = (
            record.get("sample_id"),
            record.get("model"),
            record.get("method"),
            record.get("replicate"),
        )
        if identity in indexed:
            raise ValueError("Duplicate model record")
        indexed[identity] = record
    reviewer = MODELS[-1]
    peers = MODELS[:-1]
    original, revised = [], []
    for entry in key_entries:
        directions = [by_id[row["sample_id"]] for row in entry["directions"]]
        if any(sample["id"] not in adjudicated for sample in directions):
            continue
        pair_values = {"original": [], "adjudicated": []}
        for sample in directions:
            identity = sample["id"]
            peer_records = [
                indexed.get((identity, peer, "baseline", 1), {"status": "error"}) for peer in peers
            ]
            feedback_record = indexed.get(
                (identity, reviewer, "probability_feedback", 1), {"status": "error"}
            )
            for name, gold in (
                ("original", sample["gold"]),
                ("adjudicated", adjudicated[identity]),
            ):
                relabeled = {**sample, "gold": gold}
                average = normalized_observation(relabeled, averaged(relabeled, peer_records))
                feedback = normalized_observation(relabeled, feedback_record)
                if average["valid"] and feedback["valid"]:
                    pair_values[name].append(feedback["brier"] - average["brier"])
        if all(len(values) == 2 for values in pair_values.values()):
            original.append(sum(pair_values["original"]) / 2)
            revised.append(sum(pair_values["adjudicated"]) / 2)

    return {
        "analysis": "exploratory_human_label_sensitivity_not_frozen_primary",
        "selected_pairs": len(selected),
        "directed_examples": len(expected),
        "annotator_exact_agreement": sum(a == b for a, b in zip(first_labels, second_labels))
        / len(expected),
        "annotator_cohens_kappa": _kappa(first_labels, second_labels),
        "rows_needing_adjudication": conflicts,
        "unresolved_rows": unresolved,
        "resolved_rows_with_changed_gold": changed,
        "label_changes_by_domain": dict(sorted(by_domain.items())),
        "label_changes_by_original_gold": dict(sorted(by_gold.items())),
        "same_complete_pairs": len(original),
        "original_gold_brier_delta": sum(original) / len(original) if original else None,
        "adjudicated_gold_brier_delta": sum(revised) / len(revised) if revised else None,
        "adjudicated_pair_bootstrap_95_interval": _interval(revised, seed, draws),
        "bootstrap_draws": draws,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--packet-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args()
    samples, manifest, metadata, records = load_run(args.data_dir, args.run_dir)
    selection = json.loads((args.packet_dir / "selection.json").read_text(encoding="utf-8"))
    if selection.get("dataset_sha256") != manifest["subset_sha256"]:
        raise ValueError("Review packet and frozen dataset do not match")
    result = analyze(samples, records, args.packet_dir, args.seed, args.draws)
    if result["selected_pairs"] != selection.get("source_pairs") or result[
        "directed_examples"
    ] != selection.get("directed_examples"):
        raise ValueError("Review selection counts do not match its metadata")
    result["selection"] = selection
    result["source_ledger_sha256"] = metadata["requests_sha256"]
    payload = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
