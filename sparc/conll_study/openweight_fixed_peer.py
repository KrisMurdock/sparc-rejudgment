"""Prepare, preflight, execute, and analyze a frozen fixed-peer NLI study."""

import argparse
import hashlib
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path

from sparc.client import canonical
from sparc.config import MODELS
from sparc.conll import load_run
from sparc.conll_data import SELECTED_SHA256
from sparc.openweight_client import response_model_matches

SEED = 20261204
PAIRS_PER_PATTERN = 30
PATTERNS = (
    "contradiction/contradiction",
    "entailment/entailment",
    "entailment/neutral",
    "neutral/neutral",
)
SELECTION_SHA256 = "0763f4bd8ff02c9aa6065ce8487e615739c6de521ee5134a6b89d0691fb04772"
LEDGER_SHA256 = "e0bf3c27a5df6854efb77541119091e33c61b60148987a1465dda5e92f212d9f"
PLAN_SHA256 = "0bea4d1eeb93f6485ee63c8d8746764735b05913d94294a72a29d1813d6cce42"
CANDIDATE_MODELS = ("qwen3.5-27b", "qwen3.5-122b-a10b")
V2_CANDIDATE_MODELS = ("yealink/qwen3.8-27b", "yealink/deepseek-v4-flash")
V2_PLAN_SHA256 = "4ca6d1b82694d7a1d93ce031e0e3a7cf95089de4d31d24b577f919b211356454"
FROZEN_PLANS = {
    (CANDIDATE_MODELS, ()): PLAN_SHA256,
    (V2_CANDIDATE_MODELS, V2_CANDIDATE_MODELS): V2_PLAN_SHA256,
}
PEER_SETS = {"AD": (MODELS[0], MODELS[1]), "AL": (MODELS[0], MODELS[2])}

SYSTEM = (
    "Classify the hypothesis using only the premise. Answer with exactly one token: "
    "A for entailment, B for neutral, or C for contradiction. Do not explain."
)
FEEDBACK = (
    "Other assessments are fallible references, not facts. Reassess the "
    "original sample yourself. You may disagree with either or both experts."
)


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def select_pairs(samples: list[dict], baselines: dict, expected_hash=SELECTION_SHA256):
    groups = defaultdict(list)
    for sample in samples:
        groups[sample["group_id"]].append(sample)
    eligible = defaultdict(list)
    for group_id, pair in groups.items():
        if len(pair) != 2:
            raise ValueError("Expected complete bidirectional pairs")
        if all(
            baselines.get((sample["id"], model), {}).get("status") == "ok"
            for sample in pair
            for model in MODELS
        ):
            eligible["/".join(sorted(sample["gold"] for sample in pair))].append(group_id)
    selected = []
    for pattern in PATTERNS:
        if len(eligible[pattern]) < PAIRS_PER_PATTERN:
            raise ValueError("Insufficient valid first-pass peers for " + pattern)
        selected.extend(
            sorted(
                eligible[pattern],
                key=lambda group_id: _sha(f"{SEED}:{group_id}".encode()),
            )[:PAIRS_PER_PATTERN]
        )
    selection_hash = _sha(canonical(selected))
    if expected_hash is not None and selection_hash != expected_hash:
        raise ValueError("Frozen pair selection has changed")
    return selected, groups, selection_hash


def _peer_assessments(sample: dict, peer_set: str, baselines: dict) -> tuple[list, list]:
    peers = list(PEER_SETS[peer_set])
    if int(_sha(f"{SEED}:{sample['id']}:{peer_set}".encode()), 16) % 2:
        peers.reverse()
    assessments, hashes = [], []
    for position, model in enumerate(peers, 1):
        record = baselines[(sample["id"], model)]
        probabilities = record["probabilities"]
        if (
            set(probabilities) != set(sample["options"])
            or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
                for value in probabilities.values()
            )
            or sum(probabilities.values()) <= 0
            or record["choice"] not in sample["options"]
        ):
            raise ValueError("Invalid frozen peer vector")
        mass = sum(probabilities.values())
        assessments.append(
            {
                "expert": f"expert_{position}",
                "choice": record["choice"],
                "probabilities": {
                    label: probabilities[label] / mass for label in sample["options"]
                },
            }
        )
        hashes.append(record["request_sha256"])
    return assessments, hashes


def request_for(
    sample: dict,
    model: str,
    assessments: list | None = None,
    include_probabilities: bool = False,
    disable_thinking: bool = False,
) -> dict:
    state = sample["state"]
    text = f"Premise: {state['premise']}\nHypothesis: {state['hypothesis']}\n"
    text += "Choices: A=entailment; B=neutral; C=contradiction."
    if assessments is not None:
        references = [
            {
                key: value
                for key, value in peer.items()
                if include_probabilities or key != "probabilities"
            }
            for peer in assessments
        ]
        text += "\n" + FEEDBACK + "\nPeer assessments: "
        text += json.dumps(references, ensure_ascii=False, separators=(",", ":"))
    request = {
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
        "temperature": 0,
        "max_tokens": 1,
        "logprobs": True,
        "top_logprobs": 20,
    }
    if disable_thinking:
        request["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
    return request


def build_plan(
    samples: list[dict],
    records: list[dict],
    expected_hash=SELECTION_SHA256,
    candidate_models: tuple[str, str] = CANDIDATE_MODELS,
    disable_thinking_models: tuple[str, ...] = (),
):
    if (
        len(candidate_models) != 2
        or any(not isinstance(model, str) or not model.strip() for model in candidate_models)
        or len(set(candidate_models)) != 2
    ):
        raise ValueError("Exactly two distinct candidate model IDs are required")
    if len(set(disable_thinking_models)) != len(disable_thinking_models) or not set(
        disable_thinking_models
    ).issubset(candidate_models):
        raise ValueError("Thinking controls must name candidate models exactly")
    baselines = {}
    for row in records:
        if row["method"] == "baseline" and row["replicate"] == 1:
            key = (row["sample_id"], row["model"])
            if key in baselines:
                raise ValueError("Duplicate historical peer identity")
            baselines[key] = row
    selected, groups, selection_hash = select_pairs(samples, baselines, expected_hash)
    plan = []
    for group_id in selected:
        for sample in groups[group_id]:
            for model in candidate_models:
                first = request_for(
                    sample, model, disable_thinking=model in disable_thinking_models
                )
                for condition in ("baseline", "independent_repeat"):
                    plan.append(
                        {
                            "sample_id": sample["id"],
                            "group_id": group_id,
                            "model": model,
                            "condition": condition,
                            "peer_set": None,
                            "cache_namespace": condition,
                            "peer_request_sha256": [],
                            "request": first,
                            "request_sha256": _sha(canonical(first)),
                        }
                    )
                for peer_set in PEER_SETS:
                    assessments, hashes = _peer_assessments(sample, peer_set, baselines)
                    for condition in ("label_feedback", "probability_feedback"):
                        request = request_for(
                            sample,
                            model,
                            assessments,
                            include_probabilities=condition == "probability_feedback",
                            disable_thinking=model in disable_thinking_models,
                        )
                        plan.append(
                            {
                                "sample_id": sample["id"],
                                "group_id": group_id,
                                "model": model,
                                "condition": condition,
                                "peer_set": peer_set,
                                "cache_namespace": f"{peer_set}:{condition}",
                                "peer_request_sha256": hashes,
                                "request": request,
                                "request_sha256": _sha(canonical(request)),
                            }
                        )
    random.Random(SEED).shuffle(plan)
    if len(plan) != 2880 or len(
        {(row["sample_id"], row["model"], row["cache_namespace"]) for row in plan}
    ) != len(plan):
        raise ValueError("Unexpected fixed-peer plan coverage")
    raw = b"".join(canonical(row) + b"\n" for row in plan)
    return {
        "schema_version": 1,
        "study": "conll-openweight-fixedpeer",
        "dataset_sha256": SELECTED_SHA256,
        "source_ledger_sha256": LEDGER_SHA256,
        "selection_sha256": selection_hash,
        "selected_pairs": len(selected),
        "candidate_models": list(candidate_models),
        "disable_thinking_models": list(disable_thinking_models),
        "peer_sets": {name: list(peers) for name, peers in PEER_SETS.items()},
        "planned_completions": len(plan),
        "plan_sha256": _sha(raw),
        "call_approval": "pending",
        "model_revision_mapping": "unverified",
    }, raw


def prepare(
    data_dir: Path,
    run_dir: Path,
    output_dir: Path,
    candidate_models: tuple[str, str] = CANDIDATE_MODELS,
    disable_thinking_models: tuple[str, ...] = (),
) -> dict:
    samples, manifest, metadata, records = load_run(data_dir, run_dir)
    if manifest["subset_sha256"] != SELECTED_SHA256 or metadata["requests_sha256"] != LEDGER_SHA256:
        raise ValueError("Frozen source hashes differ from protocol")
    if output_dir.exists():
        raise ValueError("Private plan directory must be new")
    summary, raw = build_plan(
        samples,
        records,
        candidate_models=candidate_models,
        disable_thinking_models=disable_thinking_models,
    )
    frozen_hash = FROZEN_PLANS.get((candidate_models, disable_thinking_models))
    if frozen_hash is not None and summary["plan_sha256"] != frozen_hash:
        raise ValueError("Frozen request plan has changed")
    output_dir.mkdir(parents=True)
    output_dir.chmod(0o700)
    for name, content in (
        ("manifest.json", canonical(summary) + b"\n"),
        ("plan.jsonl", raw),
    ):
        path = output_dir / name
        path.write_bytes(content)
        path.chmod(0o600)
    return summary


def load_plan(directory: Path) -> tuple[dict, list[dict]]:
    manifest = json.loads((directory / "manifest.json").read_bytes())
    raw = (directory / "plan.jsonl").read_bytes()
    models = manifest.get("candidate_models")
    disable_thinking_models = manifest.get("disable_thinking_models", [])
    if (
        not isinstance(models, list)
        or len(models) != 2
        or any(not isinstance(model, str) or not model.strip() for model in models)
        or len(set(models)) != 2
        or not isinstance(disable_thinking_models, list)
        or any(not isinstance(model, str) for model in disable_thinking_models)
        or len(set(disable_thinking_models)) != len(disable_thinking_models)
        or not set(disable_thinking_models).issubset(models)
        or manifest.get("schema_version") != 1
        or manifest.get("study") != "conll-openweight-fixedpeer"
        or manifest.get("plan_sha256") != _sha(raw)
        or (
            (tuple(models), tuple(disable_thinking_models)) in FROZEN_PLANS
            and _sha(raw) != FROZEN_PLANS[(tuple(models), tuple(disable_thinking_models))]
        )
        or manifest.get("dataset_sha256") != SELECTED_SHA256
        or manifest.get("source_ledger_sha256") != LEDGER_SHA256
        or manifest.get("selection_sha256") != SELECTION_SHA256
        or manifest.get("peer_sets") != {name: list(peers) for name, peers in PEER_SETS.items()}
        or manifest.get("selected_pairs") != 120
    ):
        raise ValueError("Private plan differs from the frozen protocol")
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != 2880 or manifest.get("planned_completions") != len(rows):
        raise ValueError("Private plan coverage differs from the frozen protocol")
    identities = set()
    for row in rows:
        identity = (row["sample_id"], row["model"], row["condition"], row["peer_set"])
        if (
            identity in identities
            or row["model"] not in models
            or _sha(canonical(row["request"])) != row["request_sha256"]
            or row["request"].get("model") != row["model"]
            or row["request"].get("extra_body")
            != (
                {"chat_template_kwargs": {"enable_thinking": False}}
                if row["model"] in disable_thinking_models
                else None
            )
            or "gold" in row["request"]
        ):
            raise ValueError("Invalid frozen request identity or hash")
        identities.add(identity)
    return manifest, rows


def _synthetic_preflight(
    candidate_models=CANDIDATE_MODELS, disable_thinking_models=()
) -> list[dict]:
    examples = (
        {
            "id": "preflight:entailment",
            "state": {
                "premise": "The museum is closed on Mondays.",
                "hypothesis": "The museum is not open on Mondays.",
            },
        },
        {
            "id": "preflight:contradiction",
            "state": {
                "premise": "The train arrived at noon.",
                "hypothesis": "The train did not arrive.",
            },
        },
    )
    peers = [
        {
            "expert": "expert_1",
            "choice": "contradiction",
            "probabilities": {"entailment": 0.1, "neutral": 0.1, "contradiction": 0.8},
        },
        {
            "expert": "expert_2",
            "choice": "contradiction",
            "probabilities": {"entailment": 0.2, "neutral": 0.2, "contradiction": 0.6},
        },
    ]
    rows = []
    for condition, sample in (("baseline", examples[0]), ("probability_feedback", examples[1])):
        for model in candidate_models:
            request = request_for(
                sample,
                model,
                peers if condition == "probability_feedback" else None,
                include_probabilities=condition == "probability_feedback",
                disable_thinking=model in disable_thinking_models,
            )
            rows.append(
                {
                    "sample_id": sample["id"],
                    "model": model,
                    "condition": condition,
                    "peer_set": None,
                    "request": request,
                    "request_sha256": _sha(canonical(request)),
                }
            )
    return rows


def _client(env_file: Path):
    from sparc.config import Config, environment
    from sparc.openweight_client import OpenWeightClient

    config = Config.load(environment(env_file))
    return OpenWeightClient(config.base_url, config.api_key, timeout=config.timeout)


def _preflight_checks(requests: list[dict], output_dir: Path, summary: dict) -> dict:
    from sparc.openweight_runner import read_events

    _, finished = read_events(output_dir / "journal.jsonl", requests)
    checks = []
    for index, row in enumerate(requests):
        event = finished.get(index, {})
        result = event.get("result", {})
        response_model = result.get("response_model") or event.get("audit", {}).get(
            "response_model"
        )
        checks.append(
            {
                "model": row["model"],
                "condition": row["condition"],
                "status": event.get("status", "missing"),
                "error_code": event.get("error_code"),
                "http_status": event.get("http_status"),
                "gateway_error": event.get("gateway_error"),
                "response_model": response_model,
                "response_model_matches_request": response_model_matches(
                    row["model"], response_model
                ),
                "system_fingerprint": result.get("system_fingerprint")
                or event.get("audit", {}).get("system_fingerprint"),
                "usage": result.get("usage") or event.get("audit", {}).get("usage"),
                "reasoning_tokens": event.get("audit", {}).get("reasoning_tokens"),
                "has_reasoning_content": event.get("audit", {}).get("has_reasoning_content"),
            }
        )
    return {
        **summary,
        "contract_pass": len(checks) == len(requests)
        and all(row["status"] == "ok" and row["response_model_matches_request"] for row in checks),
        "exact_weight_revision_verified": False,
        "checks": checks,
    }


def probe(
    candidate_models: tuple[str, ...],
    output_dir: Path,
    env_file: Path,
    max_rps: float,
    disable_thinking: bool = False,
) -> dict:
    import openai

    from sparc.openweight_runner import execute

    if (
        not 1 <= len(candidate_models) <= 3
        or any(not isinstance(model, str) or not model.strip() for model in candidate_models)
        or len(set(candidate_models)) != len(candidate_models)
    ):
        raise ValueError("Probe requires one to three distinct model IDs")
    disable_thinking_models = candidate_models if disable_thinking else ()
    requests = _synthetic_preflight(candidate_models, disable_thinking_models)
    request_hash = _sha(b"".join(canonical(row) + b"\n" for row in requests))
    metadata = {
        "mode": "probe",
        "plan_sha256": request_hash,
        "synthetic_request_sha256": request_hash,
        "candidate_models": list(candidate_models),
        "disable_thinking_models": list(disable_thinking_models),
        "max_calls": len(requests),
        "max_rps": max_rps,
        "sdk_version": openai.__version__,
    }
    summary = execute(
        requests,
        output_dir,
        metadata,
        _client(env_file),
        max_calls=len(requests),
        max_rps=max_rps,
        continue_on_failure=True,
    )
    report = _preflight_checks(requests, output_dir, summary)
    path = output_dir / "probe-summary.json"
    path.write_bytes(canonical(report) + b"\n")
    path.chmod(0o600)
    return report


def preflight(plan_dir: Path, output_dir: Path, env_file: Path, max_rps: float) -> dict:
    import openai

    from sparc.openweight_runner import execute

    manifest, _ = load_plan(plan_dir)
    requests = _synthetic_preflight(
        tuple(manifest["candidate_models"]), tuple(manifest.get("disable_thinking_models", []))
    )
    metadata = {
        "mode": "preflight",
        "plan_sha256": manifest["plan_sha256"],
        "synthetic_request_sha256": _sha(b"".join(canonical(row) + b"\n" for row in requests)),
        "max_calls": len(requests),
        "max_rps": max_rps,
        "sdk_version": openai.__version__,
    }
    summary = execute(
        requests,
        output_dir,
        metadata,
        _client(env_file),
        max_calls=len(requests),
        max_rps=max_rps,
        continue_on_failure=True,
    )
    report = _preflight_checks(requests, output_dir, summary)
    report_path = output_dir / "preflight-summary.json"
    report_path.write_bytes(canonical(report) + b"\n")
    report_path.chmod(0o600)
    return report


def _model_provenance(
    mapping: dict,
    candidate_models: tuple[str, ...],
    synthetic: list[dict],
    finished: dict,
    allow_unverified: bool,
) -> dict:
    if not isinstance(mapping, dict) or set(mapping) != set(candidate_models):
        raise ValueError("Provenance mapping must cover both candidate models")
    observed = {}
    for model in candidate_models:
        results = [
            finished[index]["result"]
            for index, row in enumerate(synthetic)
            if row["model"] == model
        ]
        names = {result.get("response_model") for result in results}
        fingerprints = {result.get("system_fingerprint") for result in results}
        if len(names) != 1 or len(fingerprints) != 1:
            raise ValueError(f"Preflight model identity changed for {model}")
        observed[model] = {
            "requested_model": model,
            "response_model": names.pop(),
            "system_fingerprint": fingerprints.pop(),
        }
    provenance = {}
    for model in candidate_models:
        entry = mapping[model]
        if not isinstance(entry, dict):
            raise ValueError(f"Malformed provenance mapping for {model}")
        verification = entry.get("verification")
        if verification == "verified":
            if (
                set(entry) != {"verification", "upstream_repo", "revision", "provider_confirmation"}
                or not isinstance(entry["upstream_repo"], str)
                or not entry["upstream_repo"].strip()
                or not isinstance(entry["provider_confirmation"], str)
                or not entry["provider_confirmation"].strip()
                or not isinstance(entry["revision"], str)
                or not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", entry["revision"])
            ):
                raise ValueError(f"Unverified or malformed weight mapping for {model}")
            provenance[model] = {**observed[model], **entry}
        elif verification == "unverified":
            if set(entry) != {"verification"}:
                raise ValueError(f"Unverified model entry cannot claim a revision for {model}")
            if not allow_unverified:
                raise ValueError(f"Unverified model requires explicit approval for {model}")
            if (
                not isinstance(observed[model]["system_fingerprint"], str)
                or not observed[model]["system_fingerprint"].strip()
            ):
                raise ValueError(f"Unverified model requires a stable fingerprint for {model}")
            provenance[model] = {**observed[model], "verification": "unverified"}
        else:
            raise ValueError(f"Explicit verification status is required for {model}")
    return provenance


def run_batch(arguments) -> dict:
    import openai

    from sparc.openweight_runner import execute, load_prices, read_events

    manifest, requests = load_plan(arguments.plan_dir)
    plan_hash = manifest["plan_sha256"]
    candidate_models = tuple(manifest["candidate_models"])
    frozen_key = (candidate_models, tuple(manifest.get("disable_thinking_models", [])))
    if FROZEN_PLANS.get(frozen_key) != plan_hash:
        raise ValueError("Batch requires a committed frozen model and request plan")
    if arguments.approved_plan_sha256 != plan_hash:
        raise ValueError("Explicit approval must name the exact frozen plan hash")
    preflight_raw = (arguments.preflight_dir / "preflight-summary.json").read_bytes()
    preflight_report = json.loads(preflight_raw)
    preflight_metadata = json.loads((arguments.preflight_dir / "metadata.json").read_bytes())
    synthetic = _synthetic_preflight(
        candidate_models, tuple(manifest.get("disable_thinking_models", []))
    )
    _, preflight_finished = read_events(arguments.preflight_dir / "journal.jsonl", synthetic)
    if (
        not preflight_report.get("contract_pass")
        or preflight_report.get("plan_sha256") != plan_hash
        or preflight_metadata.get("plan_sha256") != plan_hash
        or preflight_metadata.get("synthetic_request_sha256")
        != _sha(b"".join(canonical(row) + b"\n" for row in synthetic))
        or len(preflight_finished) != len(synthetic)
        or any(event.get("status") != "ok" for event in preflight_finished.values())
        or any(
            not response_model_matches(
                row["model"], preflight_finished[index]["result"].get("response_model")
            )
            for index, row in enumerate(synthetic)
        )
    ):
        raise ValueError("Both candidate endpoints must pass the frozen preflight")
    revision_raw = arguments.revision_mapping_file.read_bytes()
    revisions = json.loads(revision_raw)
    provenance = _model_provenance(
        revisions,
        candidate_models,
        synthetic,
        preflight_finished,
        arguments.allow_unverified_revisions,
    )
    expected_fingerprints = {
        model: entry["system_fingerprint"] for model, entry in provenance.items()
    }
    prices, prices_hash = load_prices(arguments.prices_file, candidate_models)
    metadata = {
        "mode": "run",
        "plan_sha256": plan_hash,
        "preflight_sha256": _sha(preflight_raw),
        "revision_mapping_sha256": _sha(revision_raw),
        "prices_sha256": prices_hash,
        "prices": prices,
        "weight_revisions": {model: entry.get("revision") for model, entry in provenance.items()},
        "model_provenance": provenance,
        "expected_fingerprints": expected_fingerprints,
        "sdk_version": openai.__version__,
        "max_calls": arguments.max_calls,
        "max_cost_cny": arguments.max_cost_cny,
        "usd_cny": arguments.usd_cny,
        "max_rps": arguments.max_rps,
        "stop_on_permanent_error": True,
        "max_consecutive_failures": 5,
    }
    return execute(
        requests,
        arguments.output_dir,
        metadata,
        _client(arguments.env_file),
        max_calls=arguments.max_calls,
        max_rps=arguments.max_rps,
        prices=prices,
        max_cost_cny=arguments.max_cost_cny,
        usd_cny=arguments.usd_cny,
        continue_on_failure=True,
        stop_on_permanent_error=True,
        max_consecutive_failures=5,
        expected_fingerprints=expected_fingerprints,
    )


def analyze_batch(arguments) -> dict:
    from sparc.conll_study.openweight_analysis import analyze
    from sparc.openweight_runner import read_events

    manifest, plan = load_plan(arguments.plan_dir)
    samples, source_manifest, metadata, old_records = load_run(
        arguments.data_dir, arguments.run_dir
    )
    if (
        source_manifest["subset_sha256"] != manifest["dataset_sha256"]
        or metadata["requests_sha256"] != manifest["source_ledger_sha256"]
    ):
        raise ValueError("Analysis source differs from the frozen plan")
    run_metadata = json.loads((arguments.execution_dir / "metadata.json").read_bytes())
    if (
        run_metadata.get("mode") != "run"
        or run_metadata.get("plan_sha256") != manifest["plan_sha256"]
    ):
        raise ValueError("Analysis requires a frozen batch journal")
    provenance = run_metadata.get("model_provenance")
    if not isinstance(provenance, dict) or set(provenance) != set(manifest["candidate_models"]):
        raise ValueError("Analysis requires explicit model provenance")
    _, finished = read_events(arguments.execution_dir / "journal.jsonl", plan)
    report = analyze(
        samples,
        old_records,
        plan,
        finished,
        arguments.bootstrap_draws,
        tuple(manifest["candidate_models"]),
    )
    report["weight_revisions"] = run_metadata.get("weight_revisions", {})
    report["model_provenance"] = provenance
    report["reproduction_status"] = (
        "verified_weight_revisions"
        if all(entry["verification"] == "verified" for entry in provenance.values())
        else "gateway_alias_fingerprint_only"
    )
    report["source_plan_sha256"] = manifest["plan_sha256"]
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_bytes(canonical(report) + b"\n")
    arguments.output.chmod(0o600)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_command = commands.add_parser("prepare")
    prepare_command.add_argument("--data-dir", type=Path, required=True)
    prepare_command.add_argument("--run-dir", type=Path, required=True)
    prepare_command.add_argument("--output-dir", type=Path, required=True)
    prepare_command.add_argument("--candidate-model", action="append", dest="candidate_models")
    prepare_command.add_argument("--disable-thinking-model", action="append", default=[])
    probe_command = commands.add_parser("probe")
    probe_command.add_argument("--model", action="append", required=True)
    probe_command.add_argument("--output-dir", type=Path, required=True)
    probe_command.add_argument("--env-file", type=Path, required=True)
    probe_command.add_argument("--max-rps", type=float, default=1.0)
    probe_command.add_argument("--disable-thinking", action="store_true")
    preflight_command = commands.add_parser("preflight")
    preflight_command.add_argument("--plan-dir", type=Path, required=True)
    preflight_command.add_argument("--output-dir", type=Path, required=True)
    preflight_command.add_argument("--env-file", type=Path, required=True)
    preflight_command.add_argument("--max-rps", type=float, default=1.0)
    run_command = commands.add_parser("run")
    run_command.add_argument("--plan-dir", type=Path, required=True)
    run_command.add_argument("--preflight-dir", type=Path, required=True)
    run_command.add_argument("--output-dir", type=Path, required=True)
    run_command.add_argument("--env-file", type=Path, required=True)
    run_command.add_argument("--prices-file", type=Path, required=True)
    run_command.add_argument("--revision-mapping-file", type=Path, required=True)
    run_command.add_argument("--allow-unverified-revisions", action="store_true")
    run_command.add_argument("--approved-plan-sha256", required=True)
    run_command.add_argument("--max-calls", type=int, required=True)
    run_command.add_argument("--max-cost-cny", type=float, required=True)
    run_command.add_argument("--usd-cny", type=float, default=7.2)
    run_command.add_argument("--max-rps", type=float, default=2.0)
    analyze_command = commands.add_parser("analyze")
    analyze_command.add_argument("--plan-dir", type=Path, required=True)
    analyze_command.add_argument("--execution-dir", type=Path, required=True)
    analyze_command.add_argument("--data-dir", type=Path, required=True)
    analyze_command.add_argument("--run-dir", type=Path, required=True)
    analyze_command.add_argument("--output", type=Path, required=True)
    analyze_command.add_argument("--bootstrap-draws", type=int, default=20000)
    arguments = parser.parse_args()
    if arguments.command == "prepare":
        summary = prepare(
            arguments.data_dir,
            arguments.run_dir,
            arguments.output_dir,
            tuple(arguments.candidate_models or CANDIDATE_MODELS),
            tuple(arguments.disable_thinking_model),
        )
    elif arguments.command == "probe":
        summary = probe(
            tuple(arguments.model),
            arguments.output_dir,
            arguments.env_file,
            arguments.max_rps,
            arguments.disable_thinking,
        )
    elif arguments.command == "preflight":
        summary = preflight(
            arguments.plan_dir, arguments.output_dir, arguments.env_file, arguments.max_rps
        )
    elif arguments.command == "run":
        summary = run_batch(arguments)
    else:
        summary = analyze_batch(arguments)
    print(json.dumps(summary, indent=2))
    if arguments.command in {"probe", "preflight"} and not summary["contract_pass"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
