"""Bounded, role-crossed GLUE diagnostic experiment for a CoNLL paper."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from .client import DecisionError
from .config import INPUT_PRICES, MODELS
from .conll_data import load_diagnostic
from .conll_metrics import analyze, markdown
from .repeated import RepeatedExperiment, write_json
from .runner import provenance


class ConllExperiment(RepeatedExperiment):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._rate_limit_streak = 0

    def evaluate_repeated(self, sample, model, method, baselines, seed, replicate):
        record = super().evaluate_repeated(sample, model, method, baselines, seed, replicate)
        with self.lock:
            self._rate_limit_streak = (
                self._rate_limit_streak + 1
                if record["status"] == "error" and record.get("http_status") == 429
                else 0
            )
            sustained = self._rate_limit_streak >= 10
        if sustained:
            raise DecisionError("sustained_rate_limit")
        return record

    def run(self, samples: list[dict], manifest: dict, seed: int) -> dict:
        if manifest.get("purpose") != "conll_linguistic_diagnostic_confirmation":
            raise ValueError("Conll experiment requires the frozen GLUE diagnostic dataset")
        binding = {
            "dataset_sha256": manifest["subset_sha256"],
            "source_sha256": provenance()["source_sha256"],
            "seed": seed,
            "study": "conll-diagnostic",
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
                "name": "conll-diagnostic",
                "conditions": [
                    "baseline",
                    "independent_repeat",
                    "label_feedback",
                    "probability_feedback",
                ],
                "reviewers": list(MODELS),
                "expected_records": len(samples) * len(MODELS) * 4,
                "feedback_schedule": "seeded_interleaved_across_examples_and_roles",
            },
            "cache_directory": str(self.cache.resolve()),
            "cache_binding": binding,
            "analysis": {"bootstrap_draws": self.bootstrap_draws, "primary_confidence": 0.95},
        }
        write_json(self.output / "metadata.json", metadata)
        try:
            initial = self.phase_repeated(
                [(sample, model, "baseline", {}, 1) for sample in samples for model in MODELS],
                seed,
            )
            if self.client.cancelled.is_set():
                raise DecisionError("authentication_budget_or_cancellation_aborting_feedback")
            if sum(row["status"] != "ok" for row in initial) > len(initial) * 0.15:
                raise DecisionError("baseline_failure_rate_exceeds_limit")
            baselines = {(row["sample_id"], row["model"]): row for row in initial}
            jobs = [(sample, model, "baseline", {}, 2) for sample in samples for model in MODELS]
            jobs.extend(
                (sample, model, method, baselines, 1)
                for sample in samples
                for model in MODELS
                for method in ("label_feedback", "probability_feedback")
            )
            self.phase_repeated(jobs, seed + 1)
            if self.client.cancelled.is_set():
                raise DecisionError("authentication_budget_or_cancellation_aborting_run")
        except BaseException as error:
            self.client.cancelled.set()
            metadata["interrupted"] = True
            metadata["interrupted_reason"] = (
                error.kind if isinstance(error, DecisionError) else type(error).__name__
            )
            self.finish(samples, metadata)
            raise
        return self.finish(samples, metadata)

    def finish(self, samples: list[dict], metadata: dict) -> dict:
        reported_cny, reported_usd, missing_usage = 0.0, 0.0, 0
        for record in self.records:
            if record["status"] != "ok":
                continue
            usage = record.get("usage", {})
            tokens = usage.get("input_tokens", usage.get("prompt_tokens"))
            if tokens is None:
                missing_usage += 1
                continue
            price, currency = INPUT_PRICES[record["model"]]
            if currency == "CNY":
                reported_cny += tokens * price / 1_000_000
            else:
                reported_usd += tokens * price / 1_000_000
        ledger = self.output / "requests.jsonl"
        if not ledger.exists():
            ledger.write_bytes(b"")
        metadata.update(
            completed_at=datetime.now(timezone.utc).isoformat(),
            records=len(self.records),
            network_attempts=self.client.budget.calls,
            cache_hits=sum(record["cache_hit"] for record in self.records),
            failures=sum(record["status"] != "ok" for record in self.records),
            reserved_input_cost_cny=self.client.budget.reserved_cost_cny,
            reported_input_cost_cny=reported_cny,
            reported_input_cost_usd=reported_usd,
            missing_usage_records=missing_usage,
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
            samples,
            self.records,
            metadata["seed"],
            self.bootstrap_draws,
            metadata["dataset"]["tags_by_group"],
        )
        write_json(self.output / "metadata.json", metadata)
        write_json(self.output / "metrics.json", metrics)
        (self.output / "report.md").write_text(markdown(metrics), encoding="utf-8")
        self.logger.info(
            "Conll diagnostic experiment saved",
            records=len(self.records),
            failures=metadata["failures"],
            network_attempts=metadata["network_attempts"],
        )
        return metadata


def load_run(data_dir: Path, run_dir: Path) -> tuple[list[dict], dict, dict, list[dict]]:
    samples, manifest = load_diagnostic(data_dir)
    metadata = json.loads((run_dir / "metadata.json").read_bytes())
    if (
        metadata.get("schema_version") != 2
        or metadata.get("study", {}).get("name") != "conll-diagnostic"
        or metadata["dataset"] != manifest
    ):
        raise ValueError("CoNLL run metadata does not match its frozen dataset")
    raw = (run_dir / "requests.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != metadata["requests_sha256"]:
        raise ValueError("CoNLL request ledger does not match metadata")
    records = [json.loads(line) for line in raw.splitlines()]
    if len(records) != metadata["records"]:
        raise ValueError("CoNLL request count does not match metadata")
    return samples, manifest, metadata, records
