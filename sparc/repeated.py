import hashlib
import json
import random
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from .client import Client, DecisionError, canonical, decode
from .config import INPUT_PRICES, MODELS
from .datasets import load
from .prompts import payload
from .repeated_metrics import REPLICATES, analyze, markdown, validate_records
from .runner import Experiment, provenance
from .study import REPEATED_METHODS, Study


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(canonical(value) + b"\n")
    temporary.chmod(0o600)
    temporary.replace(path)


class RepeatedExperiment(Experiment):
    def __init__(self, config, logger, output, cache, client=None, bootstrap_draws=20000):
        if cache.exists() and any(cache.iterdir()):
            raise ValueError(
                "Repeated runs require a new empty cache; cached replay is not repetition"
            )
        super().__init__(
            config,
            logger,
            output,
            cache,
            client=client or Client(config, logger, capture_invalid_responses=True),
            study="repeated-pipeline",
        )
        self.bootstrap_draws = bootstrap_draws

    def evaluate_repeated(self, sample, model, method, baselines, seed, replicate):
        namespace = f"replicate-{replicate}"
        record = {
            "schema_version": 2,
            "sample_id": sample["id"],
            "group_id": sample["group_id"],
            "task": sample["task"],
            "model": model,
            "method": method,
            "replicate": replicate,
            "cache_namespace": namespace,
            "observed_at": datetime.now(timezone.utc).isoformat(),
            "cache_hit": False,
        }
        cache_path = None
        try:
            request = payload(sample, model, method, baselines, seed)
            digest = hashlib.sha256(canonical(request)).hexdigest()
            record.update(request=request, request_sha256=digest)
            directory = self.cache / namespace
            directory.mkdir(exist_ok=True)
            cache_path = directory / (digest + ".json")
            with self.lock:
                request_lock = self.request_locks.setdefault((replicate, digest), threading.Lock())
            with request_lock:
                if cache_path.exists():
                    raise ValueError("Duplicate request inside a fresh replicate namespace")
                decision, metadata = self.client.decide(request)
                data = asdict(decision)
                record.update(data)
                record.update(status="ok", metadata=metadata)
                saved = {
                    "schema_version": 2,
                    "replicate": replicate,
                    "request_sha256": digest,
                    "status": "ok",
                    "decision": data,
                    "metadata": metadata,
                }
                write_json(cache_path, saved)
                record["cache_sha256"] = hashlib.sha256(cache_path.read_bytes()).hexdigest()
        except DecisionError as error:
            record.update(
                status="error",
                failure=error.kind,
                http_status=error.status,
                metadata=error.metadata,
            )
            if error.evidence is not None:
                directory = self.output / "private-evidence"
                directory.mkdir(exist_ok=True)
                directory.chmod(0o700)
                evidence_path = directory / f"{namespace}-{record['request_sha256']}.json"
                write_json(evidence_path, error.evidence)
                record["evidence_file"] = str(evidence_path.relative_to(self.output))
                record["evidence_sha256"] = hashlib.sha256(evidence_path.read_bytes()).hexdigest()
            if cache_path is not None and error.kind not in {
                "cancelled",
                "call_budget_exhausted",
                "estimated_input_cost_budget_exhausted",
            }:
                saved = {
                    "schema_version": 2,
                    "replicate": replicate,
                    "request_sha256": record["request_sha256"],
                    "status": "error",
                    "failure": error.kind,
                    "http_status": error.status,
                    "metadata": error.metadata,
                }
                write_json(cache_path, saved)
                record["cache_sha256"] = hashlib.sha256(cache_path.read_bytes()).hexdigest()
            if error.status in {401, 403} or error.kind in {
                "call_budget_exhausted",
                "estimated_input_cost_budget_exhausted",
            }:
                self.client.cancelled.set()
        except (ValueError, KeyError, TypeError) as error:
            record.update(
                status="error",
                failure="invalid_reference_or_cache",
                error_type=type(error).__name__,
            )
        with self.lock:
            self.records.append(record)
            with (self.output / "requests.jsonl").open("ab") as output:
                output.write(canonical(record) + b"\n")
            if record["status"] != "ok":
                self.logger.error(
                    "Repeated evaluation failed",
                    sample_id=sample["id"],
                    replicate=replicate,
                    method=method,
                    failure=record["failure"],
                )
            if len(self.records) % 60 == 0:
                self.logger.info(
                    "Repeated experiment progress",
                    completed=len(self.records),
                    network_attempts=self.client.budget.calls,
                )
        return record

    def phase_repeated(self, jobs, seed):
        random.Random(seed).shuffle(jobs)
        executor = ThreadPoolExecutor(max_workers=self.config.workers)
        try:
            futures = [
                executor.submit(self.evaluate_repeated, *job, seed, replicate)
                for *job, replicate in jobs
            ]
            return [future.result() for future in as_completed(futures)]
        except BaseException:
            self.client.cancelled.set()
            raise
        finally:
            executor.shutdown(wait=True, cancel_futures=True)

    def run(self, samples, manifest, seed):
        self.study.validate(samples, manifest)
        binding = {
            "schema_version": 2,
            "dataset_sha256": manifest["subset_sha256"],
            "source_sha256": provenance()["source_sha256"],
            "seed": seed,
            "replicates": 2,
            "study": "repeated-pipeline",
        }
        write_json(self.cache / "manifest.json", binding)
        metadata = {
            "schema_version": 2,
            "started_at": datetime.now(timezone.utc).isoformat(),
            **provenance(),
            "dataset": manifest,
            "config": self.config.public(),
            "seed": seed,
            "request_seeds": {"baseline": seed, "feedback": seed + 1},
            "models": list(MODELS),
            "input_prices_per_million": INPUT_PRICES,
            "study": {
                **self.study.public(len(samples)),
                "replicates": 2,
                "expected_records": len(samples) * 12,
                "feedback_schedule": "seeded_interleaved_across_sources_and_replicates",
            },
            "cache_directory": str(self.cache.resolve()),
            "cache_binding": binding,
            "analysis": {
                "bootstrap_draws": self.bootstrap_draws,
                "secondary_bootstrap_draws": min(2000, self.bootstrap_draws),
                "primary_confidence": 0.975,
                "replicates": 2,
            },
        }
        write_json(self.output / "metadata.json", metadata)
        try:
            initial = self.phase_repeated(
                [
                    (sample, model, "baseline", {}, replicate)
                    for sample in samples
                    for replicate in REPLICATES
                    for model in MODELS
                ],
                seed,
            )
            if self.client.cancelled.is_set():
                raise DecisionError("authentication_budget_or_cancellation_aborting_feedback")
            if sum(row["status"] != "ok" for row in initial) > len(initial) * 0.15:
                raise DecisionError("baseline_failure_rate_exceeds_limit")
            baselines = {
                replicate: {
                    (row["sample_id"], row["model"]): row
                    for row in initial
                    if row["replicate"] == replicate
                }
                for replicate in REPLICATES
            }
            self.phase_repeated(
                [
                    (sample, MODELS[-1], method, baselines[replicate], replicate)
                    for sample in samples
                    for replicate in REPLICATES
                    for method in REPEATED_METHODS
                ],
                seed + 1,
            )
            if self.client.cancelled.is_set():
                raise DecisionError("authentication_budget_or_cancellation_aborting_run")
        except BaseException:
            self.client.cancelled.set()
            metadata["interrupted"] = True
            self.finish(samples, metadata)
            raise
        return self.finish(samples, metadata)

    def finish(self, samples, metadata):
        cny, usd, missing = 0.0, 0.0, 0
        for record in self.records:
            if record["status"] != "ok":
                continue
            usage = record.get("usage", {})
            amount = usage.get("input_tokens", usage.get("prompt_tokens"))
            if amount is None:
                missing += 1
                continue
            price, currency = INPUT_PRICES[record["model"]]
            if currency == "CNY":
                cny += amount * price / 1_000_000
            else:
                usd += amount * price / 1_000_000
        ledger = self.output / "requests.jsonl"
        if not ledger.exists():
            ledger.write_bytes(b"")
        metadata.update(
            completed_at=datetime.now(timezone.utc).isoformat(),
            records=len(self.records),
            network_attempts=self.client.budget.calls,
            cache_hits=sum(row["cache_hit"] for row in self.records),
            reserved_input_cost_cny=self.client.budget.reserved_cost_cny,
            reported_input_cost_cny=cny,
            reported_input_cost_usd=usd,
            missing_usage_records=missing,
            failures=sum(row["status"] != "ok" for row in self.records),
            requests_sha256=hashlib.sha256(ledger.read_bytes()).hexdigest(),
            response_models={
                model: sorted(
                    {
                        row.get("response_model") or "unknown"
                        for row in self.records
                        if row["model"] == model and row["status"] == "ok"
                    }
                )
                for model in MODELS
            },
            service_version="not_exposed_by_proxy",
        )
        metrics = analyze(
            samples, self.records, metadata["seed"], bootstrap_draws=self.bootstrap_draws
        )
        write_json(self.output / "metadata.json", metadata)
        write_json(self.output / "metrics.json", metrics)
        (self.output / "report.md").write_text(markdown(metrics, metadata), encoding="utf-8")
        self.logger.info(
            "Repeated experiment saved",
            records=len(self.records),
            failures=metadata["failures"],
            network_attempts=metadata["network_attempts"],
        )
        return metadata


def load_run(data_dir, run_dir):
    samples, manifest = load(data_dir)
    Study.named("repeated-pipeline").validate(samples, manifest)
    metadata = json.loads((run_dir / "metadata.json").read_bytes())
    if (
        metadata.get("schema_version") != 2
        or metadata.get("study", {}).get("name") != "repeated-pipeline"
        or metadata["dataset"]["subset_sha256"] != manifest["subset_sha256"]
    ):
        raise ValueError("Repeated run metadata does not match the frozen dataset")
    raw = (run_dir / "requests.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != metadata["requests_sha256"]:
        raise ValueError("Repeated request ledger hash does not match metadata")
    records = [json.loads(line) for line in raw.splitlines()]
    if len(records) != metadata["records"]:
        raise ValueError("Repeated record count does not match metadata")
    validate_records(samples, records)
    return samples, manifest, metadata, records


def replay(data_dir, run_dir, output_dir, logger):
    samples, manifest, metadata, records = load_run(data_dir, run_dir)
    if output_dir.exists() or metadata.get("interrupted") or len(records) != len(samples) * 12:
        raise ValueError("Strict replay requires a complete run and a new output directory")
    cache = Path(metadata["cache_directory"])
    binding = json.loads((cache / "manifest.json").read_bytes())
    if (
        binding != metadata["cache_binding"]
        or binding["source_sha256"] != metadata["source_sha256"]
    ):
        raise ValueError("Replay cache or source version does not match the original run")
    request_seeds = metadata.get(
        "request_seeds", {"baseline": metadata["seed"], "feedback": metadata["seed"] + 1}
    )
    indexed = {sample["id"]: sample for sample in samples}
    baselines = {
        replicate: {
            (row["sample_id"], row["model"]): row
            for row in records
            if row["method"] == "baseline" and row["replicate"] == replicate
        }
        for replicate in REPLICATES
    }
    replayed, hits = [], 0
    for record in records:
        sample, replicate = indexed[record["sample_id"]], record["replicate"]
        try:
            request = payload(
                sample,
                record["model"],
                record["method"],
                baselines[replicate],
                request_seeds["baseline" if record["method"] == "baseline" else "feedback"],
            )
        except ValueError:
            if (
                record["status"] != "error"
                or record.get("failure") != "invalid_reference_or_cache"
                or "request" in record
            ):
                raise ValueError(
                    "Original failure does not match missing upstream predictions"
                ) from None
            replayed.append(dict(record))
            continue
        digest = hashlib.sha256(canonical(request)).hexdigest()
        if digest != record.get("request_sha256") or request != record.get("request"):
            raise ValueError("Original request does not match reconstruction")
        if record["cache_namespace"] != f"replicate-{replicate}":
            raise ValueError("Replay replicate namespace does not match")
        cache_path = cache / record["cache_namespace"] / (digest + ".json")
        if not cache_path.is_file() or hashlib.sha256(
            cache_path.read_bytes()
        ).hexdigest() != record.get("cache_sha256"):
            raise ValueError("Strict replay cache is missing or corrupted")
        saved = json.loads(cache_path.read_bytes())
        if (
            saved.get("schema_version") != 2
            or saved.get("replicate") != replicate
            or saved.get("request_sha256") != digest
            or saved.get("status") != record["status"]
        ):
            raise ValueError("Replay response identity does not match")
        if saved["status"] == "ok":
            decision = saved["decision"]
            decode(
                canonical(
                    {
                        "answers": {
                            "result": {
                                "type": "choice",
                                "choice": decision["choice"],
                                "probabilities": decision["probabilities"],
                            }
                        }
                    }
                ),
                sample["options"],
            )
            if any(record.get(key) != value for key, value in decision.items()):
                raise ValueError("Original decision does not match the first cached response")
        elif saved.get("failure") != record.get("failure") or saved.get(
            "http_status"
        ) != record.get("http_status"):
            raise ValueError("Original failed response does not match")
        if saved["metadata"] != record.get("metadata"):
            raise ValueError("Original response usage or attempt metadata does not match")
        if "evidence_file" in record:
            evidence = run_dir / record["evidence_file"]
            if (
                not evidence.is_file()
                or hashlib.sha256(evidence.read_bytes()).hexdigest() != record["evidence_sha256"]
            ):
                raise ValueError("Original invalid-response evidence is missing or corrupted")
        replayed.append({**record, "cache_hit": True})
        hits += 1
    metrics = analyze(
        samples, replayed, metadata["seed"], bootstrap_draws=metadata["analysis"]["bootstrap_draws"]
    )
    if canonical(metrics) + b"\n" != (run_dir / "metrics.json").read_bytes():
        raise ValueError("Strict replay does not reproduce the original metrics")
    output_dir.mkdir(parents=True)
    (output_dir / "requests.jsonl").write_bytes(
        b"".join(canonical(record) + b"\n" for record in replayed)
    )
    replay_metadata = {
        **metadata,
        "offline_replay": True,
        "analysis_provenance": provenance(),
        "reconstruction_request_seeds": request_seeds,
        "request_seed_provenance": "explicit"
        if "request_seeds" in metadata
        else "legacy_schema_v2_phase_seed_derivation_verified_per_request",
        "original_run": str(run_dir.resolve()),
        "network_attempts": 0,
        "cache_hits": hits,
        "requests_sha256": hashlib.sha256((output_dir / "requests.jsonl").read_bytes()).hexdigest(),
        "reserved_input_cost_cny": 0,
        "reported_input_cost_cny": 0,
        "reported_input_cost_usd": 0,
    }
    write_json(output_dir / "metadata.json", replay_metadata)
    write_json(output_dir / "metrics.json", metrics)
    (output_dir / "report.md").write_text(markdown(metrics, replay_metadata), encoding="utf-8")
    logger.info(
        "Strict repeated replay saved", records=len(replayed), cache_hits=hits, network_attempts=0
    )
    return replay_metadata
