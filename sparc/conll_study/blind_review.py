"""Prepare outcome-blind, domain-balanced GLUE label review packets offline."""

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

from sparc.conll_data import load_diagnostic

FIELDS = (
    "review_id",
    "direction",
    "premise",
    "hypothesis",
    "annotated_label",
    "confidence_1_to_3",
    "ambiguity_yes_no",
    "rationale",
)


def select_pairs(
    samples: list[dict], tags_by_group: dict, seed: int, per_domain: int
) -> list[tuple[str, list[dict]]]:
    if per_domain < 1:
        raise ValueError("per_domain must be positive")
    groups = defaultdict(list)
    for sample in samples:
        groups[sample["group_id"]].append(sample)
    if set(groups) != set(tags_by_group):
        raise ValueError("Tags must cover exactly the selected pairs")
    by_domain = defaultdict(list)
    for group_id, pair in groups.items():
        if len(pair) != 2 or len({sample["id"] for sample in pair}) != 2:
            raise ValueError("Each review item requires two unique directions")
        by_domain[tags_by_group[group_id]["domain"]].append(
            (group_id, sorted(pair, key=lambda sample: sample["id"]))
        )
    generator = random.Random(seed)
    selected = []
    for domain in sorted(by_domain):
        pool = sorted(by_domain[domain], key=lambda pair: pair[0])
        if len(pool) < per_domain:
            raise ValueError(f"Domain {domain} has fewer than {per_domain} source pairs")
        selected.extend(generator.sample(pool, per_domain))
    generator.shuffle(selected)
    return selected


def write_packet(
    samples: list[dict],
    tags_by_group: dict,
    output: Path,
    seed: int = 20261203,
    per_domain: int = 20,
    dataset_sha256: str | None = None,
) -> dict:
    if output.exists():
        raise ValueError("Review packet output must be a new directory")
    selected = select_pairs(samples, tags_by_group, seed, per_domain)
    output.mkdir(parents=True, mode=0o700)
    output.chmod(0o700)
    rows = []
    key = []
    for index, (group_id, pair) in enumerate(selected, start=1):
        review_id = f"R{index:04d}"
        key.append(
            {
                "review_id": review_id,
                "group_id": group_id,
                "domain": tags_by_group[group_id]["domain"],
                "directions": [
                    {
                        "direction": direction,
                        "sample_id": sample["id"],
                        "original_gold": sample["gold"],
                    }
                    for direction, sample in enumerate(pair, start=1)
                ],
            }
        )
        for direction, sample in enumerate(pair, start=1):
            rows.append(
                {
                    "review_id": review_id,
                    "direction": direction,
                    "premise": sample["state"]["premise"],
                    "hypothesis": sample["state"]["hypothesis"],
                    "annotated_label": "",
                    "confidence_1_to_3": "",
                    "ambiguity_yes_no": "",
                    "rationale": "",
                }
            )
    for filename in ("annotator_a.tsv", "annotator_b.tsv", "adjudicator.tsv"):
        path = output / filename
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS, delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
        path.chmod(0o600)
    key_path = output / "sealed_key.jsonl"
    key_path.write_text(
        "".join(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n" for item in key),
        encoding="utf-8",
    )
    key_path.chmod(0o600)
    metadata = {
        "selection": "outcome_blind_uniform_without_replacement_within_domain",
        "dataset_sha256": dataset_sha256,
        "seed": seed,
        "per_domain": per_domain,
        "source_pairs": len(selected),
        "directed_examples": len(rows),
        "domains": sorted({tags_by_group[group_id]["domain"] for group_id, _ in selected}),
    }
    metadata_path = output / "selection.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    metadata_path.chmod(0o600)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--per-domain", type=int, default=20)
    args = parser.parse_args()
    samples, manifest = load_diagnostic(args.data_dir)
    metadata = write_packet(
        samples,
        manifest["tags_by_group"],
        args.output,
        args.seed,
        args.per_domain,
        manifest["subset_sha256"],
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
