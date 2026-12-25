import contextlib
import hashlib
import io
import json
import tempfile
import threading
import unittest
from pathlib import Path

from sparc.client import Budget, Decision, DecisionError, canonical
from sparc.config import MODELS, Config
from sparc.datasets import TREC_OPTIONS, load
from sparc.logger import Logger
from sparc.runner import Experiment


class FakeClient:
    def __init__(self, config, fail_auth=False):
        self.budget = Budget(config)
        self.cancelled = threading.Event()
        self.fail_auth = fail_auth

    def decide(self, request):
        if self.cancelled.is_set():
            raise DecisionError("cancelled")
        self.budget.reserve(request["model"], len(canonical(request)))
        if self.fail_auth:
            raise DecisionError("http_error", 401)
        references = request["state"].get("expert_assessments")
        choice = "DESC" if request["model"] == MODELS[0] and not references else "NUM"
        probabilities = {label: 0.01 for label in TREC_OPTIONS}
        probabilities[choice] = 0.95
        decision = Decision(
            choice,
            probabilities,
            0.95,
            {"input_tokens": 10},
            "fake-version",
            "fake-id",
            "fake-response-sha",
        )
        return decision, {"attempts": 1, "latency_seconds": 0.01, "payload_bytes": 100}


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.config = Config("https://example.com/v1", "not-a-real-credential", workers=1)
        self.logger = Logger(self.root / "logs", {}, (self.config.api_key,))
        self.samples = [
            {
                "id": "one",
                "group_id": "one",
                "task": "trec_coarse",
                "state": {"question": "How many?"},
                "gold": "NUM",
                "options": TREC_OPTIONS,
            }
        ]
        self.manifest = {
            "schema_version": 1,
            "samples": 1,
            "independent_groups": 1,
            "subset_sha256": "fake-dataset",
            "seed": 42,
        }

    def tearDown(self):
        self.temporary.cleanup()

    def run_experiment(self, name, client):
        experiment = Experiment(
            self.config, self.logger, self.root / name, self.root / "cache", client
        )
        with contextlib.redirect_stdout(io.StringIO()):
            metadata = experiment.run(self.samples, self.manifest, 42)
        return metadata

    def test_nine_arms_generate_report_and_do_not_leak_secrets(self):
        metadata = self.run_experiment("first", FakeClient(self.config))
        self.assertEqual(metadata["records"], 9)
        self.assertEqual(metadata["network_attempts"], 9)
        self.assertEqual(metadata["failures"], 0)
        metrics = json.loads((self.root / "first" / "metrics.json").read_bytes())
        result = metrics["tasks"]["trec_coarse"]["models"][MODELS[0]]
        self.assertEqual(result["baseline"]["accuracy"], 0)
        self.assertEqual(result["probability_feedback"]["accuracy"], 1)
        self.assertTrue((self.root / "first" / "report.md").is_file())
        for path in (self.root / "first").iterdir():
            self.assertNotIn(self.config.api_key, path.read_text())

    def test_replay_uses_cache_without_billable_calls(self):
        self.run_experiment("first", FakeClient(self.config))
        metadata = self.run_experiment("replay", FakeClient(self.config))
        self.assertEqual(metadata["cache_hits"], 9)
        self.assertEqual(metadata["network_attempts"], 0)

    def test_authentication_failure_aborts_feedback(self):
        client = FakeClient(self.config, fail_auth=True)
        with self.assertRaises(DecisionError), contextlib.redirect_stdout(io.StringIO()):
            self.run_experiment("failed", client)
        metadata = json.loads((self.root / "failed" / "metadata.json").read_bytes())
        self.assertTrue(metadata["interrupted"])
        records = [
            json.loads(line)
            for line in (self.root / "failed" / "requests.jsonl").read_bytes().splitlines()
        ]
        self.assertTrue(all(row["method"] == "baseline" for row in records))

    def test_existing_run_is_not_overwritten(self):
        self.run_experiment("first", FakeClient(self.config))
        with self.assertRaises(ValueError):
            Experiment(self.config, self.logger, self.root / "first", self.root / "cache")

    def test_manifest_mismatch_rejects_modified_dataset(self):
        directory = self.root / "data"
        directory.mkdir()
        raw = canonical(self.samples[0]) + b"\n"
        manifest = dict(self.manifest, subset_sha256=hashlib.sha256(raw).hexdigest())
        (directory / "pilot.jsonl").write_bytes(raw)
        (directory / "manifest.json").write_bytes(canonical(manifest))
        self.assertEqual(load(directory)[0], self.samples)
        (directory / "pilot.jsonl").write_bytes(raw + b"\n")
        with self.assertRaises(ValueError):
            load(directory)


if __name__ == "__main__":
    unittest.main()
