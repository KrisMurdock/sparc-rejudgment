"""Bounded GLUE peer-probability temperature intervention and offline analysis."""

import argparse
import copy
import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

from sparc.client import Client, DecisionError, canonical
from sparc.config import INPUT_PRICES, MODELS, Config, environment
from sparc.conll import load_run
from sparc.conll_study.extended_analysis import _brier, _choice, _distance, _distribution, _mean
from sparc.logger import Logger
from sparc.repeated_metrics import percentile

SEED = 20261203
TEMPERATURES = (0.5, 2.0)
REVIEWER = MODELS[-1]
PAIRS_PER_PATTERN = 12


def _hash(value):
    return hashlib.sha256(value).hexdigest()


def _write_private(path, content):
    path.write_bytes(content)
    path.chmod(0o600)


def _temperature(probabilities, temperature):
    mass = sum(probabilities.values())
    if not mass or any(value < 0 for value in probabilities.values()):
        raise ValueError("Invalid peer probability vector")
    powered = {label: (value / mass) ** (1 / temperature) for label, value in probabilities.items()}
    total = sum(powered.values())
    return {label: value / total for label, value in powered.items()}


def _without_probabilities(request):
    result = copy.deepcopy(request)
    for expert in result["state"]["expert_assessments"]:
        expert.pop("probabilities")
    return result


def _treated_request(original, temperature):
    request = copy.deepcopy(original)
    for expert in request["state"]["expert_assessments"]:
        previous = expert["probabilities"]
        transformed = _temperature(previous, temperature)
        if _choice(previous, previous) != _choice(transformed, transformed):
            raise ValueError("Temperature changed peer modal label")
        expert["probabilities"] = transformed
    if _without_probabilities(request) != _without_probabilities(original):
        raise ValueError("Treatment changed a field other than peer probabilities")
    return request


def prepare(samples, records, source_sha256):
    indexed = {
        (row["sample_id"], row["model"], row["method"], row["replicate"]): row for row in records
    }
    if len(indexed) != len(records):
        raise ValueError("Duplicate frozen record identity")
    groups = defaultdict(list)
    for sample in samples:
        groups[sample["group_id"]].append(sample)
    eligible = defaultdict(list)
    for group_id, pair in groups.items():
        if len(pair) != 2:
            raise ValueError("Source pair must have two directions")
        if not all(
            indexed.get((sample["id"], model, method, 1), {}).get("status") == "ok"
            for sample in pair
            for model, method in (
                (REVIEWER, "probability_feedback"),
                (MODELS[0], "baseline"),
                (MODELS[1], "baseline"),
            )
        ):
            continue
        pattern = "/".join(sorted(sample["gold"] for sample in pair))
        eligible[pattern].append(group_id)
    if set(eligible) != {
        "entailment/entailment",
        "contradiction/contradiction",
        "neutral/neutral",
        "entailment/neutral",
    } or any(len(values) < PAIRS_PER_PATTERN for values in eligible.values()):
        raise ValueError("Insufficient complete pairs for balanced selection")
    selected = [
        group_id
        for pattern in sorted(eligible)
        for group_id in sorted(
            eligible[pattern], key=lambda value: _hash(f"{SEED}:{value}".encode())
        )[:PAIRS_PER_PATTERN]
    ]
    plan = []
    for group_id in selected:
        for sample in groups[group_id]:
            original = indexed[(sample["id"], REVIEWER, "probability_feedback", 1)]
            if original.get("request") is None:
                raise ValueError("Frozen feedback request is missing")
            for temperature in TEMPERATURES:
                request = _treated_request(original["request"], temperature)
                plan.append(
                    {
                        "sample_id": sample["id"],
                        "group_id": group_id,
                        "temperature": temperature,
                        "request": request,
                        "request_sha256": _hash(canonical(request)),
                        "control_request_sha256": original["request_sha256"],
                        "numeric_changed": canonical(request) != canonical(original["request"]),
                    }
                )
    random.Random(SEED).shuffle(plan)
    raw = b"".join(canonical(row) + b"\n" for row in plan)
    manifest = {
        "schema_version": 1,
        "study": "conll-temperature-probe",
        "source_ledger_sha256": source_sha256,
        "seed": SEED,
        "selected_pairs": selected,
        "planned_requests": len(plan),
        "numerically_changed_requests": sum(row["numeric_changed"] for row in plan),
        "temperatures": list(TEMPERATURES),
        "plan_sha256": _hash(raw),
    }
    if len(plan) != 2 * 2 * PAIRS_PER_PATTERN * 4:
        raise AssertionError("Unexpected plan length")
    return manifest, raw


def _read_plan(data_dir, source_sha256):
    manifest = json.loads((data_dir / "manifest.json").read_bytes())
    raw = (data_dir / "plan.jsonl").read_bytes()
    if manifest["source_ledger_sha256"] != source_sha256 or _hash(raw) != manifest["plan_sha256"]:
        raise ValueError("Probe plan is not bound to the frozen source ledger")
    plan = [json.loads(line) for line in raw.splitlines()]
    if len(plan) != manifest["planned_requests"] or len(plan) != 192:
        raise ValueError("Probe plan has incomplete request coverage")
    if len({(row["sample_id"], row["temperature"]) for row in plan}) != len(plan):
        raise ValueError("Probe plan has duplicate request identities")
    for row in plan:
        if _hash(canonical(row["request"])) != row["request_sha256"]:
            raise ValueError("Probe request hash mismatch")
    return manifest, plan


def run(data_dir, output_dir, source_sha256, env_file):
    manifest, plan = _read_plan(data_dir, source_sha256)
    if output_dir.exists():
        raise ValueError("Probe output already exists; a run cannot be resumed or overwritten")
    output_dir.mkdir(parents=True)
    output_dir.chmod(0o700)
    values = environment(env_file)
    config = replace(
        Config.load(values), workers=1, max_rps=2, max_attempts=2, max_calls=220, max_cost_cny=1
    )
    logger = Logger(output_dir / "logs", values, (config.api_key,))
    client = Client(config, logger)
    ledger = output_dir / "requests.jsonl"
    consecutive_429 = 0
    completed = 0
    stopped_reason = None
    for item in plan:
        row = {
            key: item[key]
            for key in (
                "sample_id",
                "group_id",
                "temperature",
                "request_sha256",
                "control_request_sha256",
            )
        }
        row["observed_at"] = datetime.now(timezone.utc).isoformat()
        try:
            decision, metadata = client.decide(item["request"])
            row.update(asdict(decision), metadata=metadata, status="ok")
            consecutive_429 = 0
        except DecisionError as error:
            row.update(
                status="error",
                failure=error.kind,
                http_status=error.status,
                metadata=error.metadata,
            )
            consecutive_429 = consecutive_429 + 1 if error.status == 429 else 0
            if (
                error.status in (401, 403)
                or error.kind in ("call_budget_exhausted", "estimated_input_cost_budget_exhausted")
                or consecutive_429 >= 3
            ):
                stopped_reason = f"{error.kind}:{error.status}"
        with ledger.open("ab") as stream:
            stream.write(canonical(row) + b"\n")
        ledger.chmod(0o600)
        completed += 1
        if completed % 16 == 0 or stopped_reason:
            logger.info(
                "Temperature probe progress",
                completed=completed,
                network_attempts=client.budget.calls,
                stopped_reason=stopped_reason,
            )
        if stopped_reason:
            break
    metadata = {
        "schema_version": 1,
        "study": "conll-temperature-probe",
        "source_ledger_sha256": source_sha256,
        "plan_sha256": manifest["plan_sha256"],
        "planned_requests": len(plan),
        "completed_records": completed,
        "network_attempts": client.budget.calls,
        "reserved_input_cost_cny": client.budget.reserved_cost_cny,
        "stopped_reason": stopped_reason,
        "ledger_sha256": _hash(ledger.read_bytes()),
    }
    _write_private(output_dir / "metadata.json", canonical(metadata) + b"\n")
    return metadata


def analyze(samples, source_records, plan, run_records, seed=SEED, draws=2000):
    samples_by_id = {sample["id"]: sample for sample in samples}
    original = {
        (row["sample_id"], row["model"], row["method"], row["replicate"]): row
        for row in source_records
    }
    planned = {(row["sample_id"], row["temperature"]): row for row in plan}
    observed = {}
    for row in run_records:
        key = (row["sample_id"], row["temperature"])
        if (
            key not in planned
            or key in observed
            or row["request_sha256"] != planned[key]["request_sha256"]
        ):
            raise ValueError("Unknown, duplicate, or mismatched intervention result")
        observed[key] = row
    groups = defaultdict(list)
    for identity, _ in planned:
        groups[samples_by_id[identity]["group_id"]].append(identity)
    result = {
        "analysis": "post_hoc_exploratory",
        "planned_pairs": len(groups),
        "planned_requests": len(plan),
        "recorded_requests": len(run_records),
        "temperatures": {},
    }
    repeat_l1 = []
    repeat_flips = 0
    for identity in sorted({identity for identity, _ in planned}):
        sample = samples_by_id[identity]
        first = _distribution(sample, original.get((identity, REVIEWER, "baseline", 1), {}))
        second = _distribution(sample, original.get((identity, REVIEWER, "baseline", 2), {}))
        if first is None or second is None:
            continue
        repeat_l1.append(_distance(first, second, sample["options"])["l1"])
        repeat_flips += _choice(first, sample["options"]) != _choice(second, sample["options"])
    result["no_peer_repeat_reference"] = {
        "valid_directions": len(repeat_l1),
        "mean_l1": _mean(repeat_l1),
        "choice_flips": repeat_flips,
        "different_prompt_and_collection_time": True,
    }
    latencies = sorted(
        row["metadata"]["latency_seconds"]
        for row in run_records
        if row["status"] == "ok" and "latency_seconds" in row.get("metadata", {})
    )
    usage = [
        row["usage"]["input_tokens"]
        for row in run_records
        if row["status"] == "ok" and "input_tokens" in row.get("usage", {})
    ]
    result["run_cost_latency"] = {
        "successful": sum(row["status"] == "ok" for row in run_records),
        "mean_latency_seconds": _mean(latencies),
        "p95_latency_seconds": percentile(latencies, 0.95) if latencies else None,
        "input_usage_observed": len(usage),
        "input_tokens": sum(usage),
        "estimated_input_cost": sum(usage) * INPUT_PRICES[REVIEWER][0] / 1_000_000,
        "estimated_input_cost_currency": INPUT_PRICES[REVIEWER][1],
    }
    for temperature in TEMPERATURES:
        pairs = []
        counts = Counter()
        input_max = []
        reviewer_max = []
        for (identity, planned_temperature), item in planned.items():
            if planned_temperature != temperature:
                continue
            experts = item["request"]["state"]["expert_assessments"]
            input_max.append(_mean([max(expert["probabilities"].values()) for expert in experts]))
            output = _distribution(
                samples_by_id[identity], observed.get((identity, temperature), {"status": "error"})
            )
            if output is not None:
                reviewer_max.append(max(output.values()))
        for identities in groups.values():
            if len(identities) != 4:
                raise ValueError("Every selected pair needs two directions and two temperatures")
            directions = sorted(set(identities))
            if len(directions) != 2:
                raise ValueError("Pair direction count mismatch")
            values = []
            for identity in directions:
                sample = samples_by_id[identity]
                before = _distribution(
                    sample, original[(identity, REVIEWER, "probability_feedback", 1)]
                )
                after = _distribution(
                    sample, observed.get((identity, temperature), {"status": "error"})
                )
                if before is None or after is None:
                    break
                labels = sample["options"]
                values.append(
                    {
                        "brier": _brier(after, sample["gold"], labels)
                        - _brier(before, sample["gold"], labels),
                        "gold_mass": after[sample["gold"]] - before[sample["gold"]],
                        "l1": _distance(before, after, labels)["l1"],
                        "flip": _choice(before, labels) != _choice(after, labels),
                    }
                )
            if len(values) == 2:
                pairs.append(_mean([row["brier"] for row in values]))
                counts["valid_directions"] += 2
                counts["flips"] += sum(row["flip"] for row in values)
                counts["l1_sum"] += sum(row["l1"] for row in values)
                counts["gold_mass_sum"] += sum(row["gold_mass"] for row in values)
        bootstrap = []
        if pairs and draws:
            generator = random.Random(seed + int(temperature * 100))
            bootstrap = sorted(_mean(generator.choices(pairs, k=len(pairs))) for _ in range(draws))
        # Every missing pair difference can lie anywhere in [-2, 2].
        missing = len(groups) - len(pairs)
        result["temperatures"][str(temperature)] = {
            "complete_pairs": len(pairs),
            "valid_directions": counts["valid_directions"],
            "brier_delta_vs_original": _mean(pairs),
            "pair_bootstrap_95_interval": [
                percentile(bootstrap, 0.025),
                percentile(bootstrap, 0.975),
            ]
            if bootstrap
            else None,
            "all_planned_missing_bounds": [
                (sum(pairs) - 2 * missing) / len(groups),
                (sum(pairs) + 2 * missing) / len(groups),
            ],
            "choice_flips": counts["flips"],
            "mean_peer_input_max_probability": _mean(input_max),
            "mean_reviewer_max_probability": _mean(reviewer_max),
            "mean_l1": counts["l1_sum"] / counts["valid_directions"]
            if counts["valid_directions"]
            else None,
            "mean_gold_mass_delta": counts["gold_mass_sum"] / counts["valid_directions"]
            if counts["valid_directions"]
            else None,
        }
    direct_pairs = []
    direct_l1 = []
    direct_flips = 0
    direct_reviewer_max = []
    for identities in groups.values():
        directions = sorted(set(identities))
        values = []
        pair_l1 = []
        pair_flips = 0
        pair_reviewer_max = []
        for identity in directions:
            sample = samples_by_id[identity]
            sharp = _distribution(sample, observed.get((identity, 0.5), {"status": "error"}))
            soft = _distribution(sample, observed.get((identity, 2.0), {"status": "error"}))
            if sharp is None or soft is None:
                break
            labels = sample["options"]
            values.append(
                _brier(sharp, sample["gold"], labels) - _brier(soft, sample["gold"], labels)
            )
            pair_l1.append(_distance(sharp, soft, labels)["l1"])
            pair_flips += _choice(sharp, labels) != _choice(soft, labels)
            pair_reviewer_max.append(max(sharp.values()) - max(soft.values()))
        if len(values) == 2:
            direct_pairs.append(_mean(values))
            direct_l1.extend(pair_l1)
            direct_flips += pair_flips
            direct_reviewer_max.append(_mean(pair_reviewer_max))
    bootstrap = []
    if direct_pairs and draws:
        generator = random.Random(seed + 5050)
        bootstrap = sorted(
            _mean(generator.choices(direct_pairs, k=len(direct_pairs))) for _ in range(draws)
        )
    result["sharp_minus_soft"] = {
        "analysis": "additional_post_hoc_within_run_contrast",
        "complete_pairs": len(direct_pairs),
        "brier_delta": _mean(direct_pairs),
        "pair_bootstrap_95_interval": [percentile(bootstrap, 0.025), percentile(bootstrap, 0.975)]
        if bootstrap
        else None,
        "choice_flips": direct_flips,
        "mean_l1": _mean(direct_l1),
        "mean_reviewer_max_probability_delta": _mean(direct_reviewer_max),
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "run", "analyze"):
        command = commands.add_parser(name)
        command.add_argument("--data-dir", type=Path, required=True)
        command.add_argument("--run-dir", type=Path, required=True)
        command.add_argument("--probe-dir", type=Path, required=True)
        if name != "prepare":
            command.add_argument("--output-dir", type=Path, required=True)
        if name == "run":
            command.add_argument("--env-file", type=Path, required=True)
    args = parser.parse_args()
    samples, _, metadata, records = load_run(args.data_dir, args.run_dir)
    source_sha256 = metadata["requests_sha256"]
    if args.command == "prepare":
        if args.probe_dir.exists():
            raise ValueError("Probe plan directory already exists")
        manifest, raw = prepare(samples, records, source_sha256)
        args.probe_dir.mkdir(parents=True)
        args.probe_dir.chmod(0o700)
        _write_private(args.probe_dir / "manifest.json", canonical(manifest) + b"\n")
        _write_private(args.probe_dir / "plan.jsonl", raw)
        print(json.dumps({key: manifest[key] for key in ("planned_requests", "plan_sha256")}))
    elif args.command == "run":
        result = run(args.probe_dir, args.output_dir, source_sha256, args.env_file)
        print(json.dumps(result))
        if result["completed_records"] != result["planned_requests"]:
            raise SystemExit(2)
    else:
        manifest, plan = _read_plan(args.probe_dir, source_sha256)
        result_dir = args.output_dir
        run_metadata = json.loads((result_dir / "metadata.json").read_bytes())
        raw = (result_dir / "requests.jsonl").read_bytes()
        if (
            run_metadata["plan_sha256"] != manifest["plan_sha256"]
            or _hash(raw) != run_metadata["ledger_sha256"]
        ):
            raise ValueError("Probe run ledger does not match its frozen plan")
        output = analyze(samples, records, plan, [json.loads(line) for line in raw.splitlines()])
        _write_private(result_dir / "analysis.json", canonical(output) + b"\n")
        print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
