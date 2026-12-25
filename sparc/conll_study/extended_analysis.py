"""Exploratory, no-network analysis of the frozen CoNLL request ledgers."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from sparc.config import INPUT_PRICES, MODELS
from sparc.conll import load_run
from sparc.repeated_metrics import normalized_observation, percentile, validate_records

CONDITIONS = ("baseline", "independent_repeat", "label_feedback", "probability_feedback")
LABELS = ("entailment", "neutral", "contradiction")
EPSILON = 1e-6


def _mean(values):
    return sum(values) / len(values) if values else None


def _distribution(sample, row):
    observed = normalized_observation(sample, row)
    return observed["probabilities"] if observed["valid"] else None


def _choice(probabilities, labels):
    return max(labels, key=probabilities.get)


def _brier(probabilities, gold, labels):
    return sum((probabilities[label] - (label == gold)) ** 2 for label in labels)


def _pool(vectors, labels, kind):
    if kind == "linear":
        weights = [1.0] * len(vectors)
    elif kind == "entropy_weighted":
        weights = [
            max(
                0.0, 1 - sum(-p * math.log(p) for p in vector.values() if p) / math.log(len(labels))
            )
            + EPSILON
            for vector in vectors
        ]
    elif kind == "vote":
        votes = Counter(_choice(vector, labels) for vector in vectors)
        return {label: votes[label] / len(vectors) for label in labels}
    elif kind == "logop":
        scores = {
            label: sum(math.log(max(vector[label], EPSILON)) for vector in vectors) / len(vectors)
            for label in labels
        }
        peak = max(scores.values())
        exp_scores = {label: math.exp(scores[label] - peak) for label in labels}
        total = sum(exp_scores.values())
        return {label: exp_scores[label] / total for label in labels}
    elif kind.startswith("temperature_"):
        temperature = float(kind.removeprefix("temperature_"))
        scaled = []
        for vector in vectors:
            scores = {label: max(vector[label], EPSILON) ** (1 / temperature) for label in labels}
            total = sum(scores.values())
            scaled.append({label: scores[label] / total for label in labels})
        return _pool(scaled, labels, "linear")
    else:
        raise ValueError(f"Unknown pool: {kind}")
    total = sum(weights)
    return {
        label: sum(weight * vector[label] for weight, vector in zip(weights, vectors)) / total
        for label in labels
    }


def _distance(before, after, labels):
    l1 = sum(abs(before[label] - after[label]) for label in labels)
    midpoint = {label: (before[label] + after[label]) / 2 for label in labels}

    def kl(left, right, smooth=0.0):
        denominator = 1 + len(labels) * smooth
        return sum(
            (left[label] + smooth)
            / denominator
            * math.log((left[label] + smooth) / (right[label] + smooth))
            for label in labels
            if left[label] + smooth
        )

    return {
        "l1": l1,
        "js_nats": (kl(before, midpoint) + kl(after, midpoint)) / 2,
        "kl_before_to_after_epsilon_1e-6_nats": kl(before, after, EPSILON),
    }


def _calibration(rows, labels):
    """One-vs-rest equal-width bins; report the exact within-bin residual."""
    n = len(rows)
    if not n:
        return None
    top_bins = defaultdict(list)
    for probabilities, gold in rows:
        choice = _choice(probabilities, labels)
        top_bins[min(int(probabilities[choice] * 10), 9)].append(
            (probabilities[choice], int(choice == gold))
        )
    ece = sum(
        abs(_mean([p for p, _ in values]) - _mean([y for _, y in values])) * len(values) / n
        for values in top_bins.values()
    )
    reliability = resolution = uncertainty = residual = 0.0
    per_class = {}
    for label in labels:
        bins = defaultdict(list)
        prevalence = _mean([int(gold == label) for _, gold in rows])
        uncertainty += prevalence * (1 - prevalence)
        for probabilities, gold in rows:
            p = probabilities[label]
            bins[min(int(p * 10), 9)].append((p, int(gold == label)))
        curve = []
        for index in range(10):
            values = bins[index]
            if not values:
                curve.append({"count": 0, "mean_probability": None, "frequency": None})
                continue
            mean_p = _mean([p for p, _ in values])
            frequency = _mean([y for _, y in values])
            weight = len(values) / n
            reliability += weight * (mean_p - frequency) ** 2
            resolution += weight * (frequency - prevalence) ** 2
            residual += weight * _mean(
                [(p - mean_p) ** 2 - 2 * (p - mean_p) * (y - frequency) for p, y in values]
            )
            curve.append({"count": len(values), "mean_probability": mean_p, "frequency": frequency})
        per_class[label] = curve
    brier = _mean([_brier(p, gold, labels) for p, gold in rows])
    assert math.isclose(brier, reliability - resolution + uncertainty + residual, abs_tol=1e-10)
    return {
        "n": n,
        "brier": brier,
        "top_label_ece_10": ece,
        "mean_max_probability": _mean([max(p.values()) for p, _ in rows]),
        "mean_entropy_nats": _mean(
            [-sum(value * math.log(value) for value in p.values() if value) for p, _ in rows]
        ),
        "zero_gold_probability": sum(p[gold] == 0 for p, gold in rows),
        "binned_reliability": reliability,
        "binned_resolution": resolution,
        "uncertainty": uncertainty,
        "within_bin_residual": residual,
        "per_class_reliability_curve": per_class,
    }


def _latency_and_cost(rows):
    successful = [row for row in rows if row["status"] == "ok"]
    latency = sorted(
        row["metadata"]["latency_seconds"]
        for row in successful
        if "latency_seconds" in row.get("metadata", {})
    )
    token_rows = [row for row in successful if row.get("usage", {}).get("input_tokens") is not None]
    costs = defaultdict(float)
    for row in token_rows:
        price, currency = INPUT_PRICES[row["model"]]
        costs[currency] += row["usage"]["input_tokens"] * price / 1_000_000
    return {
        "calls": len(rows),
        "successful": len(successful),
        "latency_observed": len(latency),
        "mean_latency_seconds": _mean(latency),
        "p95_latency_seconds": percentile(latency, 0.95) if latency else None,
        "usage_observed": len(token_rows),
        "input_tokens": sum(row["usage"]["input_tokens"] for row in token_rows),
        "output_tokens": sum(row["usage"].get("output_tokens", 0) for row in token_rows),
        "estimated_input_cost_by_currency": dict(costs),
    }


def _direction_counts(pairs, observations):
    result = {}
    for method, values in observations.items():
        counts = Counter()
        patterns = defaultdict(Counter)
        for pair in pairs.values():
            first, second = (values[sample["id"]] for sample in pair)
            if first is None or second is None:
                continue
            gold_same = pair[0]["gold"] == pair[1]["gold"]
            pattern = "/".join(sorted(sample["gold"] for sample in pair))
            choices = [_choice(values[sample["id"]], sample["options"]) for sample in pair]
            correct = [choices[index] == sample["gold"] for index, sample in enumerate(pair)]
            counts["complete_pairs"] += 1
            counts["gold_symmetric" if gold_same else "gold_asymmetric"] += 1
            counts["predicted_symmetric"] += choices[0] == choices[1]
            outcome = (
                "both_correct"
                if all(correct)
                else "both_wrong"
                if not any(correct)
                else "one_correct"
            )
            counts[outcome] += 1
            patterns[pattern]["complete_pairs"] += 1
            patterns[pattern][outcome] += 1
            patterns[pattern]["predicted_symmetric"] += choices[0] == choices[1]
            counts[f"gold/{pair[0]['gold']}/{pair[1]['gold']}"] += 1
        result[method] = {
            **dict(sorted(counts.items())),
            "gold_pattern_details": {
                name: dict(sorted(totals.items())) for name, totals in sorted(patterns.items())
            },
        }
    transitions = {}
    for before, after in (
        ("baseline", "probability_feedback"),
        ("independent_repeat", "probability_feedback"),
    ):
        counts = Counter()
        for pair in pairs.values():
            vectors = [
                [observations[method][sample["id"]] for sample in pair]
                for method in (before, after)
            ]
            if any(value is None for row in vectors for value in row):
                continue
            statuses = []
            for row in vectors:
                statuses.append(
                    sum(
                        _choice(vector, sample["options"]) == sample["gold"]
                        for vector, sample in zip(row, pair)
                    )
                )
            counts[f"{statuses[0]}_to_{statuses[1]}"] += 1
        transitions[f"{before}_to_{after}"] = dict(sorted(counts.items()))
    return {"methods": result, "joint_correctness_transitions": transitions}


def _behavior(samples, indexed, reviewer, observations, peer_vectors):
    result = {}
    for method in ("independent_repeat", "label_feedback", "probability_feedback"):
        comparisons = {}
        for reference in ("baseline", "independent_repeat"):
            if reference == method:
                continue
            distances = []
            counts = Counter()
            strata = defaultdict(list)
            for sample in samples:
                identity = sample["id"]
                first, second = observations[reference][identity], observations[method][identity]
                peers = peer_vectors[identity]
                if first is None or second is None or any(peer is None for peer in peers):
                    continue
                labels = sample["options"]
                distances.append(_distance(first, second, labels))
                before, after = _choice(first, labels), _choice(second, labels)
                peer_choices = [_choice(peer, labels) for peer in peers]
                counts["valid_directions"] += 1
                counts["flips"] += before != after
                counts["to_neutral"] += before != "neutral" and after == "neutral"
                counts["away_from_neutral"] += before == "neutral" and after != "neutral"
                if peer_choices[0] == peer_choices[1]:
                    counts["peer_consensus_directions"] += 1
                    counts["toward_peer_consensus"] += (
                        before != peer_choices[0] and after == peer_choices[0]
                    )
                    counts["away_from_peer_consensus"] += (
                        before == peer_choices[0] and after != peer_choices[0]
                    )
                consensus = _pool(peers, labels, "linear")
                peer_confidence = max(consensus.values())
                disagreement = _distance(peers[0], peers[1], labels)["l1"]
                stratum = (
                    "low"
                    if peer_confidence < 0.6
                    else "medium"
                    if peer_confidence < 0.8
                    else "high",
                    "low" if disagreement < 0.5 else "medium" if disagreement < 1.0 else "high",
                )
                strata[("confidence", stratum[0])].append(distances[-1]["l1"])
                strata[("disagreement", stratum[1])].append(distances[-1]["l1"])
            comparisons[reference] = {
                "counts": dict(counts),
                "mean_distances": {
                    key: _mean([row[key] for row in distances])
                    for key in ("l1", "js_nats", "kl_before_to_after_epsilon_1e-6_nats")
                },
                "l1_by_peer_stratum": {
                    f"{kind}/{name}": {"n": len(values), "mean": _mean(values)}
                    for (kind, name), values in sorted(strata.items())
                },
            }
        result[method] = comparisons
    return result


def summarize_glue(samples, records):
    indexed = {}
    pairs = defaultdict(list)
    for sample in samples:
        pairs[sample["group_id"]].append(sample)
    if any(len(pair) != 2 for pair in pairs.values()):
        raise ValueError("GLUE requires two directions per source pair")
    for row in records:
        key = (row["sample_id"], row["model"], row["method"], row["replicate"])
        if key in indexed:
            raise ValueError("Duplicate request identity")
        indexed[key] = row
    result = {"analysis": "post_hoc_exploratory", "planned_pairs": len(pairs), "models": {}}
    for reviewer in MODELS:
        peers = [model for model in MODELS if model != reviewer]
        observations = {method: {} for method in CONDITIONS}
        peer_vectors = {}
        pooled = {
            kind: {}
            for kind in (
                "linear",
                "logop",
                "entropy_weighted",
                "vote",
                "temperature_0.7",
                "temperature_1.3",
            )
        }
        for sample in samples:
            identity = sample["id"]
            labels = sample["options"]
            for method in CONDITIONS:
                ledger_method, replicate = (
                    ("baseline", 2) if method == "independent_repeat" else (method, 1)
                )
                observations[method][identity] = _distribution(
                    sample,
                    indexed.get(
                        (identity, reviewer, ledger_method, replicate), {"status": "error"}
                    ),
                )
            peer_vectors[identity] = [
                _distribution(
                    sample, indexed.get((identity, peer, "baseline", 1), {"status": "error"})
                )
                for peer in peers
            ]
            for kind in pooled:
                pooled[kind][identity] = (
                    _pool(peer_vectors[identity], labels, kind)
                    if all(peer is not None for peer in peer_vectors[identity])
                    else None
                )
        diversity_gain = []
        for sample in samples:
            identity = sample["id"]
            vectors = peer_vectors[identity]
            if any(vector is None for vector in vectors):
                continue
            labels = sample["options"]
            individual = _mean([_brier(p, sample["gold"], labels) for p in vectors])
            pooled_brier = _brier(pooled["linear"][identity], sample["gold"], labels)
            gain = sum((vectors[0][label] - vectors[1][label]) ** 2 for label in labels) / 4
            assert math.isclose(individual - pooled_brier, gain, abs_tol=1e-10)
            diversity_gain.append(gain)
        calibrated = {}
        for method, values in {
            **observations,
            **{f"peer_{kind}": values for kind, values in pooled.items()},
        }.items():
            calibrated[method] = _calibration(
                [
                    (values[sample["id"]], sample["gold"])
                    for sample in samples
                    if values[sample["id"]] is not None
                ],
                samples[0]["options"],
            )
        pair_deltas = {}
        for kind, values in pooled.items():
            deltas = []
            for pair in pairs.values():
                if all(
                    observations["probability_feedback"][sample["id"]] is not None
                    and values[sample["id"]] is not None
                    for sample in pair
                ):
                    deltas.append(
                        _mean(
                            [
                                _brier(
                                    observations["probability_feedback"][sample["id"]],
                                    sample["gold"],
                                    sample["options"],
                                )
                                - _brier(values[sample["id"]], sample["gold"], sample["options"])
                                for sample in pair
                            ]
                        )
                    )
            pair_deltas[kind] = {
                "complete_pairs": len(deltas),
                "feedback_minus_pool_brier": _mean(deltas),
            }
        cost_rows = defaultdict(list)
        for row in records:
            if row["model"] == reviewer:
                method = (
                    "independent_repeat"
                    if row["method"] == "baseline" and row["replicate"] == 2
                    else row["method"]
                )
                cost_rows[method].append(row)
        result["models"][reviewer] = {
            "peer_pool_diversity_gain_over_mean_individual_brier": {
                "valid_directions": len(diversity_gain),
                "mean_gain": _mean(diversity_gain),
            },
            "calibration": calibrated,
            "feedback_minus_peer_pool": pair_deltas,
            "behavior": _behavior(samples, indexed, reviewer, observations, peer_vectors),
            "directions": _direction_counts(
                pairs, {**observations, "peer_average": pooled["linear"]}
            ),
            "cost_latency": {method: _latency_and_cost(cost_rows[method]) for method in CONDITIONS},
        }
    return result


def summarize_repeated(samples, records):
    indexed = validate_records(samples, records)
    output = {}
    for task in sorted({sample["task"] for sample in samples}):
        selected = [sample for sample in samples if sample["task"] == task]
        counts = Counter()
        for sample in selected:
            for replicate in (1, 2):
                peers = [
                    _distribution(sample, indexed[(sample["id"], replicate, peer, "baseline")])
                    for peer in MODELS[:2]
                ]
                reviewer = _distribution(
                    sample, indexed[(sample["id"], replicate, MODELS[-1], "baseline")]
                )
                if reviewer is None or any(peer is None for peer in peers):
                    continue
                labels = sample["options"]
                average = _pool(peers, labels, "linear")
                counts["valid_replicates"] += 1
                counts["peer_disagreement"] += _choice(peers[0], labels) != _choice(
                    peers[1], labels
                )
                counts["peer_pair_l1_sum"] += _distance(peers[0], peers[1], labels)["l1"]
                counts["peer_average_correct"] += _choice(average, labels) == sample["gold"]
                counts["reviewer_correct"] += _choice(reviewer, labels) == sample["gold"]
        n = counts["valid_replicates"]
        output[task] = {
            "sources": len(selected),
            "valid_replicates": n,
            "peer_disagreement_rate": counts["peer_disagreement"] / n if n else None,
            "mean_peer_l1": counts["peer_pair_l1_sum"] / n if n else None,
            "peer_average_accuracy": counts["peer_average_correct"] / n if n else None,
            "reviewer_baseline_accuracy": counts["reviewer_correct"] / n if n else None,
        }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--repeated-data-dir", type=Path, required=True)
    parser.add_argument("--repeated-run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    samples, _, metadata, records = load_run(args.data_dir, args.run_dir)
    repeated_samples = [
        json.loads(line)
        for line in (args.repeated_data_dir / "pilot.jsonl").read_text().splitlines()
    ]
    repeated_records = [
        json.loads(line)
        for line in (args.repeated_run_dir / "requests.jsonl").read_text().splitlines()
    ]
    report = {
        "glue_ledger_sha256": metadata["requests_sha256"],
        "glue": summarize_glue(samples, records),
        "anli_trec": summarize_repeated(repeated_samples, repeated_records),
    }
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(rendered)
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
