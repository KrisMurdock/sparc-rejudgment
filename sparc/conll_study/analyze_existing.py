"""Reproduce descriptive class-level results from the frozen repeated experiment.

This is an offline paper analysis. It never calls a model or changes the
pre-registered primary comparison in ``repeated_metrics``.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from sparc.config import MODELS
from sparc.repeated_metrics import averaged, normalized_observation, validate_records

METHODS = ("peer_average", "baseline_luna", "probability_feedback", "reflection_labels")


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def analyze(data_dir: Path, run_dir: Path) -> dict:
    samples = _load_jsonl(data_dir / "pilot.jsonl")
    records = _load_jsonl(run_dir / "requests.jsonl")
    indexed = validate_records(samples, records)
    expected = len(samples) * 2 * 6
    if len(records) != expected:
        raise ValueError(f"Expected {expected} complete records, got {len(records)}")
    if any(row["status"] != "ok" for row in records):
        raise ValueError("Descriptive paper analysis requires complete valid responses")

    result = {"study": "repeated-pipeline-v1", "analysis": "descriptive_post_hoc", "tasks": {}}
    for task in sorted({sample["task"] for sample in samples}):
        task_samples = [sample for sample in samples if sample["task"] == task]
        classes = {}
        for gold in sorted({sample["gold"] for sample in task_samples}):
            selected = [sample for sample in task_samples if sample["gold"] == gold]
            observations = {method: [] for method in METHODS}
            for sample in selected:
                for replicate in (1, 2):
                    key = (sample["id"], replicate)
                    peers = [indexed[(*key, model, "baseline")] for model in MODELS[:2]]
                    raw = {
                        "peer_average": averaged(sample, peers),
                        "baseline_luna": indexed[(*key, MODELS[-1], "baseline")],
                        "probability_feedback": indexed[(*key, MODELS[-1], "probability_feedback")],
                        "reflection_labels": indexed[(*key, MODELS[-1], "reflection_labels")],
                    }
                    for method, record in raw.items():
                        observations[method].append(normalized_observation(sample, record))
            classes[gold] = {
                "independent_sources": len(selected),
                "responses_per_method": len(selected) * 2,
                "methods": {
                    method: {
                        "correct": sum(row["correct"] for row in rows),
                        "brier": sum(row["brier"] for row in rows) / len(rows),
                        "high_confidence_errors": sum(row["high_confidence_error"] for row in rows),
                        "choices": dict(sorted(Counter(row["choice"] for row in rows).items())),
                    }
                    for method, rows in observations.items()
                },
            }
        result["tasks"][task] = {"independent_sources": len(task_samples), "classes": classes}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/repeated-pipeline"))
    parser.add_argument("--run-dir", type=Path, default=Path("results/repeated-pipeline-v1"))
    args = parser.parse_args()
    print(json.dumps(analyze(args.data_dir, args.run_dir), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
