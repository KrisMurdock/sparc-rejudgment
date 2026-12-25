"""Offline request-contract and repeatability audit for the CoNLL run."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from sparc.client import canonical
from sparc.config import MODELS
from sparc.conll import load_run


def _without_peer_probabilities(request: dict) -> dict:
    return {
        **request,
        "state": {
            **request["state"],
            "expert_assessments": [
                {key: value for key, value in expert.items() if key != "probabilities"}
                for expert in request["state"]["expert_assessments"]
            ],
        },
    }


def audit(samples: list[dict], records: list[dict]) -> dict:
    sample_ids = {sample["id"] for sample in samples}
    indexed = {}
    by_condition = defaultdict(list)
    for row in records:
        key = (row.get("sample_id"), row.get("model"), row.get("method"), row.get("replicate"))
        if (
            row.get("sample_id") not in sample_ids
            or row.get("model") not in MODELS
            or row.get("status") not in {"ok", "error"}
            or key in indexed
        ):
            raise ValueError("Invalid or duplicate audit record")
        if row.get("request") is not None and hashlib.sha256(
            canonical(row["request"])
        ).hexdigest() != row.get("request_sha256"):
            raise ValueError("Recorded request hash differs from request bytes")
        indexed[key] = row
        by_condition[(row["model"], row["method"], row["replicate"])].append(row)

    result = {"record_count": len(records), "conditions": {}, "reviewers": {}}
    for (model, method, replicate), rows in sorted(by_condition.items()):
        failures = Counter(
            f"{row.get('failure', 'unknown')}:{row.get('http_status', 'none')}"
            for row in rows
            if row["status"] == "error"
        )
        latencies = sorted(
            row["metadata"]["latency_seconds"]
            for row in rows
            if row["status"] == "ok" and "latency_seconds" in row.get("metadata", {})
        )
        mismatches = sum(
            row["probabilities"][row["choice"]] + 1e-12 < max(row["probabilities"].values())
            for row in rows
            if row["status"] == "ok"
        )
        result["conditions"][f"{model}/{method}/{replicate}"] = {
            "records": len(rows),
            "ok": sum(row["status"] == "ok" for row in rows),
            "failures": dict(sorted(failures.items())),
            "choice_probability_argmax_mismatches": mismatches,
            "median_success_latency_seconds": median(latencies) if latencies else None,
        }

    for model in MODELS:
        repeated = Counter()
        l1 = []
        feedback = Counter()
        for sample in samples:
            identity = sample["id"]
            first = indexed.get((identity, model, "baseline", 1))
            second = indexed.get((identity, model, "baseline", 2))
            if first and second and first["status"] == second["status"] == "ok":
                if first.get("request_sha256") != second.get("request_sha256"):
                    raise ValueError("Independent repeat changed baseline request bytes")
                if first.get("cache_namespace") == second.get("cache_namespace"):
                    raise ValueError("Independent repeat reused a cache namespace")
                repeated["paired_valid"] += 1
                repeated["choice_flips"] += first["choice"] != second["choice"]
                first_mass = sum(first["probabilities"].values())
                second_mass = sum(second["probabilities"].values())
                l1.append(
                    sum(
                        abs(
                            first["probabilities"][label] / first_mass
                            - second["probabilities"][label] / second_mass
                        )
                        for label in sample["options"]
                    )
                )
                if first.get("response_sha256") and second.get("response_sha256"):
                    repeated["paired_response_hashes"] += 1
                    repeated["identical_response_hashes"] += (
                        first["response_sha256"] == second["response_sha256"]
                    )

            labels = indexed.get((identity, model, "label_feedback", 1))
            probabilities = indexed.get((identity, model, "probability_feedback", 1))
            if labels and probabilities and labels.get("request") and probabilities.get("request"):
                feedback["paired_requests"] += 1
                if canonical(labels["request"]) != canonical(
                    _without_peer_probabilities(probabilities["request"])
                ):
                    raise ValueError("Feedback requests differ beyond peer probability fields")
                feedback["only_probability_fields_differ"] += 1

        result["reviewers"][model] = {
            "independent_repeat": {
                "paired_valid": repeated["paired_valid"],
                "choice_flips": repeated["choice_flips"],
                "mean_probability_l1": sum(l1) / len(l1) if l1 else None,
                "paired_response_hashes": repeated["paired_response_hashes"],
                "identical_response_hashes": repeated["identical_response_hashes"],
            },
            "feedback_request_control": {
                "paired_requests": feedback["paired_requests"],
                "only_probability_fields_differ": feedback["only_probability_fields_differ"],
            },
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/conll-diagnostic"))
    parser.add_argument("--run-dir", type=Path, default=Path("results/conll-diagnostic-v1"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    samples, _, _, records = load_run(args.data_dir, args.run_dir)
    report = json.dumps(audit(samples, records), indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
