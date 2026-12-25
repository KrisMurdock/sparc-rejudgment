"""Post-hoc GLUE tag comparisons matched on domain and bidirectional gold pattern."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from sparc.config import MODELS
from sparc.conll import load_run
from sparc.conll_metrics import _index
from sparc.repeated_metrics import averaged, normalized_observation


def balance(rows: list[dict], family: str, min_per_cell: int = 5) -> dict:
    if min_per_cell < 1:
        raise ValueError("Minimum per cell must be positive")
    tagged = [row for row in rows if row["tags"].get(family)]
    untagged = [row for row in rows if not row["tags"].get(family)]
    strata = defaultdict(lambda: {True: [], False: []})
    for row in rows:
        strata[(row["domain"], row["gold_pattern"])][bool(row["tags"].get(family))].append(
            row["brier_delta"]
        )
    eligible = [
        (values[True], values[False])
        for values in strata.values()
        if len(values[True]) >= min_per_cell and len(values[False]) >= min_per_cell
    ]
    covered = sum(len(yes) + len(no) for yes, no in eligible)
    matched_difference = (
        sum(
            (len(yes) + len(no))
            * (sum(yes) / len(yes) - sum(no) / len(no))
            for yes, no in eligible
        )
        / covered
        if covered
        else None
    )
    return {
        "tagged_pairs": len(tagged),
        "untagged_pairs": len(untagged),
        "tagged_mean_brier_delta": sum(row["brier_delta"] for row in tagged) / len(tagged)
        if tagged
        else None,
        "untagged_mean_brier_delta": sum(row["brier_delta"] for row in untagged) / len(untagged)
        if untagged
        else None,
        "shared_strata": len(eligible),
        "shared_strata_pairs": covered,
        "excluded_pairs": len(rows) - covered,
        "standardized_tag_minus_untagged": matched_difference,
        "minimum_pairs_per_tag_status_in_stratum": min_per_cell,
    }


def summarize(samples: list[dict], tags_by_group: dict, records: list[dict]) -> dict:
    groups = defaultdict(list)
    for sample in samples:
        groups[sample["group_id"]].append(sample)
    if set(groups) != set(tags_by_group) or any(len(pair) != 2 for pair in groups.values()):
        raise ValueError("Tags and source pairs must match the frozen selection")
    indexed = _index(samples, records)
    reviewer = MODELS[-1]
    peers = MODELS[:-1]
    rows = []
    for group_id, pair in groups.items():
        differences = []
        for sample in pair:
            identity = sample["id"]
            peer_records = [
                indexed.get((identity, peer, "baseline", 1), {"status": "error"})
                for peer in peers
            ]
            average = normalized_observation(sample, averaged(sample, peer_records))
            feedback = normalized_observation(
                sample,
                indexed.get((identity, reviewer, "probability_feedback", 1), {"status": "error"}),
            )
            if average["valid"] and feedback["valid"]:
                differences.append(feedback["brier"] - average["brier"])
        if len(differences) == 2:
            metadata = tags_by_group[group_id]
            rows.append(
                {
                    "domain": metadata["domain"],
                    "gold_pattern": "/".join(sorted(sample["gold"] for sample in pair)),
                    "tags": metadata["coarse"],
                    "brier_delta": sum(differences) / 2,
                }
            )
    families = sorted({family for row in rows for family in row["tags"]})
    return {
        "analysis": "post_hoc_descriptive_no_causal_tag_interpretation",
        "planned_pairs": len(groups),
        "complete_pairs": len(rows),
        "matching_strata": "source_domain_by_unordered_bidirectional_gold_pattern",
        "standardization": "pooled_pair_count_in_shared_strata_with_at_least_five_per_tag_status",
        "families": {family: balance(rows, family) for family in families},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    samples, manifest, metadata, records = load_run(args.data_dir, args.run_dir)
    result = summarize(samples, manifest["tags_by_group"], records)
    result["source_ledger_sha256"] = metadata["requests_sha256"]
    payload = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
