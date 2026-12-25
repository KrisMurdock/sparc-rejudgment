import contextlib
import hashlib
import io
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from sparc.cli import main
from sparc.client import Budget, Decision, DecisionError, canonical
from sparc.config import Config
from sparc.conll import ConllExperiment, load_run
from sparc.conll_metrics import analyze
from sparc.datasets import ANLI_OPTIONS
from sparc.logger import Logger


class MockClient:
    def __init__(self, config, auth=None):
        self.budget = Budget(config)
        self.cancelled = threading.Event()
        self.requests = []
        self.auth = auth
        self.lock = threading.Lock()

    def decide(self, request):
        if self.cancelled.is_set():
            raise DecisionError("cancelled")
        self.budget.reserve(request["model"], len(canonical(request)))
        with self.lock:
            self.requests.append(request)
        if self.auth:
            raise DecisionError("http_error", self.auth)
        probabilities = {"entailment": 0.8, "neutral": 0.1, "contradiction": 0.1}
        return Decision(
            "entailment",
            probabilities,
            0.8,
            {"input_tokens": 10},
            "mock-version",
            "mock-id",
            "mock-response-hash",
        ), {"attempts": 1, "latency_seconds": 0.01, "payload_bytes": len(canonical(request))}


def samples():
    return [
        {
            "id": f"glue:diagnostic:0:{direction}",
            "group_id": "glue:pair:one",
            "task": "anli_nli",
            "state": {"premise": premise, "hypothesis": hypothesis},
            "gold": gold,
            "options": ANLI_OPTIONS,
        }
        for direction, premise, hypothesis, gold in (
            (0, "The cat sat.", "An animal sat.", "entailment"),
            (1, "An animal sat.", "The cat sat.", "neutral"),
        )
    ]


class ConllRunnerTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.samples = samples()
        self.data = self.root / "data"
        self.data.mkdir()
        raw = b"".join(canonical(row) + b"\n" for row in self.samples)
        self.manifest = {
            "schema_version": 1,
            "purpose": "conll_linguistic_diagnostic_confirmation",
            "seed": 42,
            "samples": 2,
            "independent_groups": 1,
            "subset_sha256": hashlib.sha256(raw).hexdigest(),
            "tags_by_group": {
                "glue:pair:one": {
                    "domain": "Artificial",
                    "coarse": {
                        "Lexical Semantics": [],
                        "Predicate-Argument Structure": [],
                        "Logic": ["Negation"],
                        "Knowledge": [],
                    },
                }
            },
        }
        (self.data / "pilot.jsonl").write_bytes(raw)
        (self.data / "manifest.json").write_bytes(canonical(self.manifest))
        self.config = Config(
            "https://example.com/llmproxy/v1",
            "secret-test-value",
            workers=2,
            max_calls=50,
            max_cost_cny=1,
        )
        self.logger = Logger(self.root / "logs", {}, (self.config.api_key,))

    def tearDown(self):
        self.temporary.cleanup()

    def test_all_roles_and_independent_second_pass_are_genuine_calls(self):
        client = MockClient(self.config)
        with contextlib.redirect_stdout(io.StringIO()):
            metadata = ConllExperiment(
                self.config,
                self.logger,
                self.root / "run",
                self.root / "cache",
                client=client,
                bootstrap_draws=80,
            ).run(self.samples, self.manifest, 42)
        self.assertEqual(metadata["records"], 24)
        self.assertEqual(metadata["network_attempts"], 24)
        self.assertEqual(metadata["cache_hits"], 0)
        ledger = (self.root / "run/requests.jsonl").read_bytes()
        rows = [json.loads(line) for line in ledger.splitlines()]
        baseline = [row for row in rows if row["method"] == "baseline"]
        self.assertEqual(len(baseline), 12)
        self.assertEqual(len({row["request_sha256"] for row in baseline}), 6)
        self.assertEqual({row["replicate"] for row in baseline}, {1, 2})
        for row in rows:
            self.assertNotIn("gold", row["request"]["state"])
            self.assertNotIn("group_id", row["request"]["state"])
        loaded_samples, _, _, loaded_records = load_run(self.data, self.root / "run")
        offline = analyze(loaded_samples, loaded_records, 42, 80, self.manifest["tags_by_group"])
        self.assertEqual((self.root / "run/metrics.json").read_bytes(), canonical(offline) + b"\n")
        self.assertIn(
            "coarse/Logic",
            offline["reviewers"]["azure/gpt-6-luna-decision"]["linguistic_slices"],
        )
        probabilities = next(row for row in rows if row["method"] == "probability_feedback")
        labels = next(
            row
            for row in rows
            if row["method"] == "label_feedback"
            and row["sample_id"] == probabilities["sample_id"]
            and row["model"] == probabilities["model"]
        )
        self.assertEqual(probabilities["request"]["questions"], labels["request"]["questions"])
        for full, label_only in zip(
            probabilities["request"]["state"]["expert_assessments"],
            labels["request"]["state"]["expert_assessments"],
        ):
            choice_only = {key: value for key, value in full.items() if key != "probabilities"}
            self.assertEqual(choice_only, label_only)

    def test_authentication_aborts_and_preserves_partial_evidence(self):
        client = MockClient(self.config, auth=401)
        experiment = ConllExperiment(
            self.config,
            self.logger,
            self.root / "run",
            self.root / "cache",
            client=client,
            bootstrap_draws=20,
        )
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(DecisionError):
            experiment.run(self.samples, self.manifest, 42)
        metadata = json.loads((self.root / "run/metadata.json").read_bytes())
        self.assertTrue(metadata["interrupted"])
        self.assertLessEqual(metadata["network_attempts"], 6)

    def test_sustained_rate_limit_aborts_before_ruining_the_sample(self):
        examples = []
        for pair in range(6):
            for direction, source in enumerate(self.samples):
                examples.append(
                    {
                        **source,
                        "id": f"glue:diagnostic:{pair}:{direction}",
                        "group_id": f"glue:pair:{pair}",
                        "state": {
                            "premise": f"{pair}: {source['state']['premise']}",
                            "hypothesis": source["state"]["hypothesis"],
                        },
                    }
                )
        manifest = {**self.manifest, "tags_by_group": {}}
        client = MockClient(self.config, auth=429)
        experiment = ConllExperiment(
            self.config,
            self.logger,
            self.root / "run",
            self.root / "cache",
            client=client,
            bootstrap_draws=0,
        )
        with (
            contextlib.redirect_stdout(io.StringIO()),
            self.assertRaisesRegex(DecisionError, "sustained_rate_limit"),
        ):
            experiment.run(examples, manifest, 42)
        metadata = json.loads((self.root / "run/metadata.json").read_bytes())
        self.assertTrue(metadata["interrupted"])
        self.assertEqual(metadata["interrupted_reason"], "sustained_rate_limit")
        self.assertLessEqual(metadata["network_attempts"], 14)

    def test_pair_level_missingness_bounds_and_ledger_integrity(self):
        client = MockClient(self.config)
        with contextlib.redirect_stdout(io.StringIO()):
            ConllExperiment(
                self.config,
                self.logger,
                self.root / "run",
                self.root / "cache",
                client=client,
                bootstrap_draws=20,
            ).run(self.samples, self.manifest, 42)
        _, _, _, records = load_run(self.data, self.root / "run")
        reduced = [
            row
            for row in records
            if not (
                row["sample_id"] == self.samples[0]["id"]
                and row["model"] == "azure/gpt-6-luna-decision"
                and row["method"] == "probability_feedback"
            )
        ]
        metrics = analyze(self.samples, reduced, 42, 0, self.manifest["tags_by_group"])
        self.assertEqual(metrics["primary"]["complete_pairs"], 0)
        self.assertEqual(metrics["primary"]["all_planned_brier_missing_bounds"], [-1.0, 1.0])
        ledger = self.root / "run/requests.jsonl"
        ledger.write_bytes(ledger.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "ledger"):
            load_run(self.data, self.root / "run")

    def test_cli_rejects_missing_credentials_without_calls(self):
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("sparc.repeated.Client", side_effect=AssertionError("network forbidden")),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            code = main(
                [
                    "--log-dir",
                    str(self.root / "cli-logs"),
                    "run-conll",
                    "--data-dir",
                    str(self.data),
                    "--results-dir",
                    str(self.root),
                    "--run-name",
                    "no-creds",
                ]
            )
        self.assertEqual(code, 1)
        self.assertFalse((self.root / "no-creds").exists())

    def test_cli_refuses_nonfrozen_dataset_before_constructing_client(self):
        env_file = self.root / "test.env"
        env_file.write_text(
            f"SPARC_BASE_URL={self.config.base_url}\nSPARC_API_KEY={self.config.api_key}\n"
        )
        with (
            patch("sparc.repeated.Client", side_effect=AssertionError("network forbidden")),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            code = main(
                [
                    "--env-file",
                    str(env_file),
                    "--log-dir",
                    str(self.root / "cli-logs"),
                    "run-conll",
                    "--data-dir",
                    str(self.data),
                    "--results-dir",
                    str(self.root),
                    "--run-name",
                    "wrong-data",
                ]
            )
        self.assertEqual(code, 1)
        self.assertFalse((self.root / "wrong-data").exists())


if __name__ == "__main__":
    unittest.main()
