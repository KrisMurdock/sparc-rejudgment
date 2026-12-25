"""Descriptive, pair-level GLUE direction analysis outside the frozen run scorer."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from sparc.config import MODELS
from sparc.conll import load_run
from sparc.repeated_metrics import averaged, normalized_observation

METHODS = (
    "peer_average",
    "baseline",
    "independent_repeat",
    "label_feedback",
    "probability_feedback",
)


def summarize(samples: list[dict], records: list[dict]) -> dict:
    identities = {sample["id"]: sample for sample in samples}
    indexed = {}
    for row in records:
        sample = identities.get(row.get("sample_id"))
        key = (row.get("sample_id"), row.get("model"), row.get("method"), row.get("replicate"))
        if (
            sample is None
            or row.get("schema_version") != 2
            or row.get("group_id") != sample["group_id"]
            or row.get("model") not in MODELS
            or row.get("status") not in {"ok", "error"}
            or key in indexed
        ):
            raise ValueError("Invalid or duplicate direction-analysis record")
        indexed[key] = row

    groups = defaultdict(list)
    for sample in samples:
        groups[sample["group_id"]].append(sample)
    asymmetric = []
    for pair in groups.values():
        if len(pair) != 2:
            raise ValueError("Direction analysis requires exactly two examples per pair")
        if {sample["gold"] for sample in pair} == {"entailment", "neutral"}:
            asymmetric.append(sorted(pair, key=lambda sample: sample["gold"]))

    result = {"planned_asymmetric_pairs": len(asymmetric), "reviewers": {}}
    for reviewer in MODELS:
        observed = {method: {} for method in METHODS}
        for pair in asymmetric:
            for sample in pair:
                identity = sample["id"]
                peers = [
                    indexed.get((identity, peer, "baseline", 1), {"status": "error"})
                    for peer in MODELS
                    if peer != reviewer
                ]
                raw = {
                    "peer_average": averaged(sample, peers),
                    "baseline": indexed.get(
                        (identity, reviewer, "baseline", 1), {"status": "error"}
                    ),
                    "independent_repeat": indexed.get(
                        (identity, reviewer, "baseline", 2), {"status": "error"}
                    ),
                    "label_feedback": indexed.get(
                        (identity, reviewer, "label_feedback", 1), {"status": "error"}
                    ),
                    "probability_feedback": indexed.get(
                        (identity, reviewer, "probability_feedback", 1),
                        {"status": "error"},
                    ),
                }
                for method, record in raw.items():
                    observed[method][identity] = normalized_observation(sample, record)

        detail = {}
        for method in METHODS:
            counts = Counter()
            for pair in asymmetric:
                entailment, neutral = pair
                first = observed[method][entailment["id"]]
                second = observed[method][neutral["id"]]
                if not first["valid"] or not second["valid"]:
                    continue
                counts["complete_pairs"] += 1
                counts["both_correct"] += first["correct"] and second["correct"]
                counts["entailment_correct"] += first["correct"]
                counts["neutral_correct"] += second["correct"]
                counts[f"predicted/{first['choice']}/{second['choice']}"] += 1
            detail[method] = {
                "complete_pairs": counts["complete_pairs"],
                "both_correct": counts["both_correct"],
                "entailment_correct": counts["entailment_correct"],
                "neutral_correct": counts["neutral_correct"],
                "predicted_patterns": {
                    name.removeprefix("predicted/"): count
                    for name, count in sorted(counts.items())
                    if name.startswith("predicted/")
                },
            }

        transitions = Counter()
        for pair in asymmetric:
            outcomes = []
            for method in ("peer_average", "probability_feedback"):
                values = [observed[method][sample["id"]] for sample in pair]
                if not all(value["valid"] for value in values):
                    break
                outcomes.append(all(value["correct"] for value in values))
            if len(outcomes) == 2:
                transitions["complete_pairs"] += 1
                transitions["both_to_not_both"] += outcomes == [True, False]
                transitions["not_both_to_both"] += outcomes == [False, True]
        result["reviewers"][reviewer] = {
            "methods": detail,
            "peer_average_to_probability_feedback": dict(transitions),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/conll-diagnostic"))
    parser.add_argument("--run-dir", type=Path, default=Path("results/conll-diagnostic-v1"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    samples, _, _, records = load_run(args.data_dir, args.run_dir)
    report = json.dumps(summarize(samples, records), indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
