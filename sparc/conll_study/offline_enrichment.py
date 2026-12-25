"""Exploratory, no-network comparisons on the frozen CoNLL diagnostic run."""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from sparc.config import MODELS
from sparc.conll import load_run
from sparc.repeated_metrics import normalized_observation, percentile


def _average(sample: dict, records: list[dict]) -> dict:
    observed = [normalized_observation(sample, record) for record in records]
    if not all(row["valid"] for row in observed):
        return normalized_observation(sample, {"status": "error"})
    labels = tuple(sample["options"])
    probabilities = {
        label: sum(row["probabilities"][label] for row in observed) / len(observed)
        for label in labels
    }
    return normalized_observation(
        sample,
        {
            "status": "ok",
            "choice": max(labels, key=probabilities.get),
            "probabilities": probabilities,
        },
    )


def _paired(
    samples: list[dict],
    before: dict,
    after: dict,
    seed: int,
    draws: int = 0,
    require_full_pairs: bool = False,
) -> dict:
    groups = defaultdict(list)
    for sample in samples:
        first, second = before[sample["id"]], after[sample["id"]]
        if first["valid"] and second["valid"]:
            groups[sample["group_id"]].append(
                (second["brier"] - first["brier"], second["correct"] - first["correct"])
            )
    pair_values = [
        (sum(row[0] for row in values) / len(values), sum(row[1] for row in values) / len(values))
        for values in groups.values()
        if not require_full_pairs or len(values) == 2
    ]
    result = {
        "pairs": len(pair_values),
        "directed_examples": sum(
            len(values) for values in groups.values() if not require_full_pairs or len(values) == 2
        ),
        "brier_delta": sum(row[0] for row in pair_values) / len(pair_values)
        if pair_values
        else None,
        "accuracy_delta": sum(row[1] for row in pair_values) / len(pair_values)
        if pair_values
        else None,
        "pair_bootstrap_95_interval": None,
    }
    if draws and pair_values:
        values = [row[0] for row in pair_values]
        generator = random.Random(seed)
        bootstrap = sorted(
            sum(generator.choices(values, k=len(values))) / len(values) for _ in range(draws)
        )
        result["pair_bootstrap_95_interval"] = [
            percentile(bootstrap, 0.025),
            percentile(bootstrap, 0.975),
        ]
    return result


def summarize(
    samples: list[dict], records: list[dict], seed: int = 20261203, draws: int = 2000
) -> dict:
    """Keep both directions together; strata may contribute one direction per pair."""
    if len({sample["id"] for sample in samples}) != len(samples):
        raise ValueError("Sample IDs must be unique")
    groups = defaultdict(list)
    for sample in samples:
        groups[sample["group_id"]].append(sample)
    if not groups or any(len(pair) != 2 for pair in groups.values()):
        raise ValueError("Each source pair must contain two directions")
    sample_by_id = {sample["id"]: sample for sample in samples}
    indexed = {}
    for record in records:
        identity = (
            record.get("sample_id"),
            record.get("model"),
            record.get("method"),
            record.get("replicate"),
        )
        sample = sample_by_id.get(record.get("sample_id"))
        if (
            sample is None
            or record.get("schema_version") != 2
            or record.get("group_id") != sample["group_id"]
            or record.get("model") not in MODELS
            or record.get("status") not in {"ok", "error"}
            or identity in indexed
        ):
            raise ValueError("Invalid or duplicate diagnostic record")
        indexed[identity] = record

    output = {
        "analysis": "post_hoc_exploratory",
        "pair_unit": "unordered_text_pair; within-stratum pairs may contain one direction",
        "planned_pairs": len(groups),
        "bootstrap_draws": draws,
        "reviewers": {},
    }
    for role_index, reviewer in enumerate(MODELS):
        peers = tuple(model for model in MODELS if model != reviewer)
        observed = {
            name: {}
            for name in (
                *peers,
                "reviewer_first",
                "repeat",
                "feedback",
                "peer_average",
                "three_way_average",
            )
        }
        peer_flags = {}
        for sample in samples:
            identity = sample["id"]

            def get(model: str, method: str, replicate: int = 1) -> dict:
                return indexed.get((identity, model, method, replicate), {"status": "error"})

            peer_records = [get(peer, "baseline") for peer in peers]
            reviewer_first = get(reviewer, "baseline")
            for peer, record in zip(peers, peer_records):
                observed[peer][identity] = normalized_observation(sample, record)
            observed["reviewer_first"][identity] = normalized_observation(sample, reviewer_first)
            observed["repeat"][identity] = normalized_observation(
                sample, get(reviewer, "baseline", 2)
            )
            observed["feedback"][identity] = normalized_observation(
                sample, get(reviewer, "probability_feedback")
            )
            observed["peer_average"][identity] = _average(sample, peer_records)
            observed["three_way_average"][identity] = _average(
                sample, [*peer_records, reviewer_first]
            )
            first, second = (observed[peer][identity] for peer in peers)
            if first["valid"] and second["valid"]:
                peer_flags[identity] = {
                    "agreement": "agree" if first["choice"] == second["choice"] else "disagree",
                    "correct_peers": str(int(first["correct"]) + int(second["correct"])),
                }

        complete = [
            sample
            for pair in groups.values()
            if all(
                observed["feedback"][sample["id"]]["valid"]
                and observed["peer_average"][sample["id"]]["valid"]
                for sample in pair
            )
            for sample in pair
        ]
        comparisons = {
            name: _paired(
                complete,
                observed[name],
                observed["feedback"],
                seed + role_index * 10 + offset,
                draws,
                require_full_pairs=True,
            )
            for offset, name in enumerate(
                (*peers, "peer_average", "three_way_average", "reviewer_first", "repeat")
            )
        }
        decomposition_samples = [
            sample
            for pair in groups.values()
            if all(
                observed[method][direction["id"]]["valid"]
                for direction in pair
                for method in ("peer_average", "repeat", "feedback")
            )
            for sample in pair
        ]
        decomposition = {
            name: _paired(
                decomposition_samples,
                observed[before],
                observed[after],
                seed + role_index * 10 + 7 + offset,
                draws,
                require_full_pairs=True,
            )
            for offset, (name, before, after) in enumerate(
                (
                    ("feedback_minus_peer_average", "peer_average", "feedback"),
                    ("repeat_minus_peer_average", "peer_average", "repeat"),
                    ("feedback_minus_repeat", "repeat", "feedback"),
                )
            )
        }
        strata = {}
        for dimension in ("agreement", "correct_peers"):
            strata[dimension] = {}
            for value in sorted({flags[dimension] for flags in peer_flags.values()}):
                selected = [
                    sample
                    for sample in samples
                    if peer_flags.get(sample["id"], {}).get(dimension) == value
                ]
                strata[dimension][value] = {
                    "feedback_minus_peer_average": _paired(
                        selected, observed["peer_average"], observed["feedback"], seed
                    ),
                    "feedback_minus_repeat": _paired(
                        selected, observed["repeat"], observed["feedback"], seed
                    ),
                }
        output["reviewers"][reviewer] = {
            "peers": list(peers),
            "complete_primary_pairs": len(complete) // 2,
            "comparisons": comparisons,
            "same_pair_decomposition": decomposition,
            "strata": strata,
        }
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args()
    if args.draws < 0:
        parser.error("--draws must be nonnegative")
    samples, _, metadata, records = load_run(args.data_dir, args.run_dir)
    result = summarize(samples, records, args.seed, args.draws)
    result["source_ledger_sha256"] = metadata["requests_sha256"]
    payload = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
