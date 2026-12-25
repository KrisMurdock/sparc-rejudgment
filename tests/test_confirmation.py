import contextlib
import hashlib
import io
import json
import tempfile
import threading
import unittest
from collections import Counter
from pathlib import Path

from sparc.client import Budget, Decision, canonical
from sparc.config import MODELS, Config
from sparc.datasets import HALU_OPTIONS, HALU_URL, load, prepare_confirmation
from sparc.logger import Logger
from sparc.metrics import source_randomization
from sparc.prompts import payload, shuffled_references
from sparc.runner import Experiment


class ConfirmationClient:
    def __init__(self, config):
        self.budget = Budget(config)
        self.cancelled = threading.Event()

    def decide(self, request):
        self.budget.reserve(request["model"], len(canonical(request)))
        probability = 0.6 + self.budget.calls / 1000
        decision = Decision(
            "supported",
            {"supported": probability, "unsupported": 1 - probability},
            probability,
            {"input_tokens": 10},
            "mock-confirmation",
            None,
            "mock-response",
        )
        return decision, {"attempts": 1, "latency_seconds": 0.01, "payload_bytes": 100}


class ConfirmationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.rows = [
            {
                "knowledge": f"Evidence {position}",
                "question": f"Question {position}?",
                "right_answer": "Right",
                "hallucinated_answer": "Wrong",
            }
            for position in range(10)
        ]
        self.rows.append(dict(self.rows[0]))
        self.raw = b"\n".join(canonical(row) for row in self.rows) + b"\n"
        self.raw_path = self.root / "halu.jsonl"
        self.raw_path.write_bytes(self.raw)
        self.pilot = self.root / "pilot"
        self.pilot.mkdir()
        self.write_pilot()

    def tearDown(self):
        self.temporary.cleanup()

    def write_pilot(self):
        rows = []
        for label, field in [("supported", "right_answer"), ("unsupported", "hallucinated_answer")]:
            rows.append(
                {
                    "id": "halu:qa:0:" + label,
                    "group_id": "halu:qa:0",
                    "task": "halu_grounded",
                    "state": {
                        "knowledge": self.rows[0]["knowledge"],
                        "question": self.rows[0]["question"],
                        "answer": self.rows[0][field],
                    },
                    "gold": label,
                    "options": HALU_OPTIONS,
                }
            )
        raw = b"\n".join(canonical(row) for row in rows) + b"\n"
        manifest = {
            "schema_version": 1,
            "samples": 2,
            "independent_groups": 1,
            "seed": 42,
            "subset_sha256": hashlib.sha256(raw).hexdigest(),
            "sources": [
                {
                    "dataset": "HaluEval QA",
                    "url": HALU_URL,
                    "sha256": hashlib.sha256(self.raw).hexdigest(),
                }
            ],
        }
        (self.pilot / "pilot.jsonl").write_bytes(raw)
        (self.pilot / "manifest.json").write_bytes(canonical(manifest))

    def prepare(self, name="confirmation"):
        directory = self.root / name
        manifest = prepare_confirmation(directory, self.raw_path, self.pilot, 6, 20261201)
        return directory, load(directory)[0], manifest

    def test_sampling_excludes_source_ids_and_duplicate_content(self):
        _, samples, manifest = self.prepare()
        self.assertEqual(len(samples), 12)
        self.assertEqual(len({row["group_id"] for row in samples}), 6)
        self.assertEqual(manifest["purpose"], "independent_confirmation")
        self.assertEqual(set(Counter(row["group_id"] for row in samples).values()), {2})
        self.assertFalse({"halu:qa:0", "halu:qa:10"} & {row["group_id"] for row in samples})
        self.assertEqual(self.prepare("repeat")[1], samples)

    def test_source_mismatch_and_output_overwrite_are_rejected(self):
        directory, _, _ = self.prepare()
        with self.assertRaises(ValueError):
            prepare_confirmation(directory, self.raw_path, self.pilot, 6, 20261201)
        self.raw_path.write_bytes(self.raw + b"\n")
        with self.assertRaises(ValueError):
            self.prepare("changed-source")
        self.assertFalse((self.root / "changed-source").exists())

    def test_shuffle_preserves_labels_and_probability_distribution_without_gold(self):
        _, samples, _ = self.prepare()
        baselines = {}
        for position, sample in enumerate(samples):
            for model in MODELS:
                probability = 0.6 + position / 100
                baselines[(sample["id"], model)] = {
                    "status": "ok",
                    "choice": "supported",
                    "probabilities": {"supported": probability, "unsupported": 1 - probability},
                }
        shuffled = shuffled_references(samples, baselines, MODELS[-1], 20261201)
        self.assertEqual(shuffled, shuffled_references(samples, baselines, MODELS[-1], 20261201))
        for model in MODELS[:-1]:
            original = [
                canonical(baselines[(sample["id"], model)]["probabilities"]) for sample in samples
            ]
            changed = [
                canonical(shuffled[(sample["id"], model)]["probabilities"]) for sample in samples
            ]
            self.assertEqual(sorted(original), sorted(changed))
            for sample in samples:
                result = shuffled[(sample["id"], model)]
                donor = next(
                    row for row in samples if row["id"] == result["probability_donor_sample_id"]
                )
                self.assertNotEqual(sample["group_id"], donor["group_id"])
                self.assertEqual(result["choice"], baselines[(sample["id"], model)]["choice"])
        request = payload(samples[0], MODELS[-1], "shuffled_probability_feedback", shuffled, 42)
        original = payload(samples[0], MODELS[-1], "probability_feedback", baselines, 42)
        self.assertEqual(request["questions"], original["questions"])
        self.assertNotIn("gold", json.dumps(request))
        self.assertNotIn("donor", json.dumps(request))

    def test_fixed_reviewer_has_six_records_per_sample_and_replays_without_calls(self):
        _, samples, manifest = self.prepare()
        config = Config("https://example.com/v1", "mock-only", workers=1)
        logger = Logger(self.root / "logs", {}, (config.api_key,))
        for name in ["live-mock", "replay"]:
            client = ConfirmationClient(config)
            experiment = Experiment(
                config,
                logger,
                self.root / name,
                self.root / "cache",
                client,
                study="halu-confirmation",
            )
            with contextlib.redirect_stdout(io.StringIO()):
                metadata = experiment.run(samples, manifest, 20261201)
            self.assertEqual(metadata["records"], 72)
            if name == "replay":
                self.assertEqual(metadata["network_attempts"], 0)
            else:
                self.assertEqual(metadata["network_attempts"], 72)
            metrics = json.loads((self.root / name / "metrics.json").read_bytes())
            models = metrics["tasks"]["halu_grounded"]["models"]
            self.assertEqual(set(models[MODELS[0]]), {"baseline"})
            self.assertIn("shuffled_probability_feedback", models[MODELS[-1]])
            self.assertIn("primary", metrics["confirmation"])
            records = [
                json.loads(line)
                for line in (self.root / name / "requests.jsonl").read_bytes().splitlines()
            ]
            self.assertTrue(
                all(row["model"] == MODELS[-1] for row in records if row["method"] != "baseline")
            )
            self.assertTrue(
                all(
                    "reference_probability_donors" in row
                    for row in records
                    if row["method"] == "shuffled_probability_feedback"
                )
            )

    def test_confirmation_profile_rejects_pilot_data_before_calls(self):
        samples, manifest = load(self.pilot)
        config = Config("https://example.com/v1", "mock-only")
        client = ConfirmationClient(config)
        experiment = Experiment(
            config,
            Logger(self.root / "logs", {}, ()),
            self.root / "invalid",
            self.root / "cache",
            client,
            study="halu-confirmation",
        )
        with self.assertRaises(ValueError):
            experiment.run(samples, manifest, 42)
        self.assertEqual(client.budget.calls, 0)

    def test_pilot_profile_rejects_confirmation_data_before_calls(self):
        _, samples, manifest = self.prepare()
        config = Config("https://example.com/v1", "mock-only")
        client = ConfirmationClient(config)
        experiment = Experiment(
            config,
            Logger(self.root / "logs", {}, ()),
            self.root / "wrong-profile",
            self.root / "cache",
            client,
        )
        with self.assertRaises(ValueError):
            experiment.run(samples, manifest, 20261201)
        self.assertEqual(client.budget.calls, 0)

    def test_source_randomization_known_exact_value(self):
        samples = [
            {"id": str(position), "group_id": str(position), "gold": "yes"} for position in range(6)
        ]
        baseline = [{"sample_id": row["id"], "status": "ok", "choice": "no"} for row in samples]
        reviewed = [dict(row, choice="yes") for row in baseline]
        result = source_randomization(samples, baseline, reviewed, 42)
        self.assertEqual(result["p_two_sided"], 0.03125)
        self.assertEqual(result["method"], "exact_source_sign_flip")
        self.assertEqual(source_randomization(samples, reviewed, reviewed, 42)["p_two_sided"], 1)

    def test_source_randomization_monte_carlo_is_bounded_and_reproducible(self):
        samples = [
            {"id": str(position), "group_id": str(position), "gold": "yes"}
            for position in range(17)
        ]
        baseline = [{"sample_id": row["id"], "status": "ok", "choice": "no"} for row in samples]
        reviewed = [dict(row, choice="yes") for row in baseline]
        result = source_randomization(samples, baseline, reviewed, 42)
        self.assertEqual(result["method"], "monte_carlo_source_sign_flip")
        self.assertEqual(result["draws"], 20000)
        self.assertGreater(result["p_two_sided"], 0)
        self.assertLess(result["p_two_sided"], 0.01)
        self.assertEqual(result, source_randomization(samples, baseline, reviewed, 42))

    def test_probability_shuffle_rejects_single_source_stratum(self):
        samples, _ = load(self.pilot)
        baselines = {
            (sample["id"], model): {
                "status": "ok",
                "choice": "supported",
                "probabilities": {"supported": 0.7, "unsupported": 0.3},
            }
            for sample in samples
            for model in MODELS
        }
        with self.assertRaises(ValueError):
            shuffled_references(samples, baselines, MODELS[-1], 42)


if __name__ == "__main__":
    unittest.main()
