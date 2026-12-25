import hashlib
import json
import random
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from .client import Client, DecisionError, canonical, decode
from .config import INPUT_PRICES, MODELS, Config
from .logger import Logger
from .metrics import analyze, markdown
from .prompts import payload, shuffled_references
from .study import Study


def provenance() -> dict:
    root = Path(__file__).resolve().parent.parent
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=root, text=True, stderr=subprocess.DEVNULL
            )
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        commit, dirty = "unavailable", True
    content = b"".join(
        path.name.encode() + path.read_bytes() for path in sorted((root / "sparc").glob("*.py"))
    )
    return {
        "git_sha": commit,
        "git_dirty": dirty,
        "source_sha256": hashlib.sha256(content).hexdigest(),
    }


class Experiment:
    def __init__(
        self, config: Config, logger: Logger, output: Path, cache: Path, client=None, study="pilot"
    ):
        self.study = Study.named(study)
        if output.exists():
            raise ValueError(
                "Run directory already exists; choose a new run name to reuse caches safely"
            )
        output.mkdir(parents=True)
        cache.mkdir(parents=True, exist_ok=True)
        self.config, self.logger, self.output, self.cache = config, logger, output, cache
        self.client = client or Client(config, logger)
        self.records = []
        self.lock = threading.Lock()
        self.request_locks = {}
        self.audits = {}

    def evaluate(self, sample: dict, model: str, method: str, baselines: dict, seed: int) -> dict:
        record = {
            "schema_version": 1,
            "sample_id": sample["id"],
            "group_id": sample["group_id"],
            "task": sample["task"],
            "model": model,
            "method": method,
            "observed_at": datetime.now(timezone.utc).isoformat(),
            "cache_hit": False,
        }
        try:
            request = payload(sample, model, method, baselines, seed, self.audits)
            digest = hashlib.sha256(canonical(request)).hexdigest()
            record["request_sha256"] = digest
            record["request"] = request
            if method == "audit_reflection":
                record["audit_request_sha256"] = self.audits[sample["id"]]["request_sha256"]
            if method == "shuffled_probability_feedback":
                record["reference_probability_donors"] = {
                    expert: baselines[(sample["id"], expert)]["probability_donor_sample_id"]
                    for expert in MODELS
                    if expert != model
                }
            with self.lock:
                request_lock = self.request_locks.setdefault(digest, threading.Lock())
            with request_lock:
                cache_path = self.cache / (digest + ".json")
                if cache_path.exists():
                    saved = json.loads(cache_path.read_bytes())
                    if saved["schema_version"] != 1 or saved["request_sha256"] != digest:
                        raise ValueError("Invalid cache identity")
                    data = saved["decision"]
                    decode(
                        canonical(
                            {
                                "answers": {
                                    "result": {
                                        "type": "choice",
                                        "choice": data["choice"],
                                        "probabilities": data["probabilities"],
                                        "confidence": data["confidence"],
                                    }
                                }
                            }
                        ),
                        request["questions"]["result"]["criteria"],
                    )
                    record.update(data)
                    record["metadata"] = saved["metadata"]
                    record["cache_hit"] = True
                else:
                    decision, metadata = self.client.decide(request)
                    data = asdict(decision)
                    saved = {
                        "schema_version": 1,
                        "request_sha256": digest,
                        "decision": data,
                        "metadata": metadata,
                    }
                    temporary = cache_path.with_suffix(".tmp")
                    temporary.write_bytes(canonical(saved) + b"\n")
                    temporary.replace(cache_path)
                    record.update(data)
                    record["metadata"] = metadata
            record["status"] = "ok"
        except DecisionError as error:
            record.update(status="error", failure=error.kind, http_status=error.status)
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
            completed = len(self.records)
            if record["status"] != "ok":
                self.logger.error(
                    "Decision evaluation failed",
                    model=model,
                    method=method,
                    sample_id=sample["id"],
                    failure=record["failure"],
                )
            if completed % 30 == 0:
                self.logger.info(
                    "Experiment progress",
                    completed=completed,
                    network_attempts=self.client.budget.calls,
                )
        return record

    def phase(
        self,
        samples: list[dict],
        method: str,
        baselines: dict,
        seed: int,
        models=MODELS,
        jobs=None,
    ) -> list[dict]:
        self.logger.info("Starting experiment phase", method=method, samples=len(samples))
        executor = ThreadPoolExecutor(max_workers=self.config.workers)
        try:
            work = (
                jobs
                if jobs is not None
                else [(sample, model, method, baselines) for sample in samples for model in models]
            )
            futures = [
                executor.submit(self.evaluate, sample, model, condition, references, seed)
                for sample, model, condition, references in work
            ]
            return [future.result() for future in as_completed(futures)]
        except BaseException:
            self.client.cancelled.set()
            raise
        finally:
            executor.shutdown(wait=True, cancel_futures=True)

    def run(self, samples: list[dict], manifest: dict, seed: int) -> dict:
        self.study.validate(samples, manifest)
        metadata = {
            "schema_version": 1,
            "started_at": datetime.now(timezone.utc).isoformat(),
            **provenance(),
            "dataset": manifest,
            "config": self.config.public(),
            "seed": seed,
            "models": list(MODELS),
            "input_prices_per_million": INPUT_PRICES,
            "study": self.study.public(len(samples)),
        }
        (self.output / "metadata.json").write_bytes(canonical(metadata) + b"\n")
        try:
            initial = self.phase(samples, "baseline", {}, seed)
            baselines = {(row["sample_id"], row["model"]): row for row in initial}
            if any(row.get("http_status") in {401, 403} for row in initial):
                raise DecisionError("authentication_failed_aborting_feedback")
            if sum(row["status"] != "ok" for row in initial) > len(initial) * 0.15:
                raise DecisionError("baseline_failure_rate_exceeds_limit")
            shuffled = (
                shuffled_references(samples, baselines, self.study.reviewers[0], seed)
                if "shuffled_probability_feedback" in self.study.feedback_methods
                else None
            )
            for method in self.study.auxiliary_methods:
                audits = self.phase(samples, method, {}, seed, self.study.reviewers)
                self.audits = {row["sample_id"]: row for row in audits}
                if any(row["status"] != "ok" for row in audits):
                    raise DecisionError("evidence_audit_failed_aborting_refinement")
            if self.study.name != "pilot":
                jobs = [
                    (
                        sample,
                        reviewer,
                        method,
                        shuffled if method == "shuffled_probability_feedback" else baselines,
                    )
                    for sample in samples
                    for reviewer in self.study.reviewers
                    for method in self.study.feedback_methods
                ]
                random.Random(seed).shuffle(jobs)
                self.phase(samples, "interleaved_feedback", {}, seed, self.study.reviewers, jobs)
            else:
                for method in self.study.feedback_methods:
                    self.phase(samples, method, baselines, seed, self.study.reviewers)
        except BaseException:
            self.client.cancelled.set()
            metadata["interrupted"] = True
            self.finish(samples, metadata)
            raise
        return self.finish(samples, metadata)

    def finish(self, samples: list[dict], metadata: dict) -> dict:
        cny, usd, missing = 0.0, 0.0, 0
        for record in self.records:
            if record["status"] != "ok" or record["cache_hit"]:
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
        )
        metrics = analyze(samples, self.records, metadata["seed"], self.study.name)
        (self.output / "metadata.json").write_bytes(canonical(metadata) + b"\n")
        (self.output / "metrics.json").write_bytes(canonical(metrics) + b"\n")
        (self.output / "report.md").write_text(markdown(metrics, metadata), encoding="utf-8")
        self.logger.info(
            "Experiment report saved",
            directory=str(self.output),
            records=metadata["records"],
            failures=metadata["failures"],
        )
        return metadata
