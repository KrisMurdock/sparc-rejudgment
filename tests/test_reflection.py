import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from test_confirmation import ConfirmationClient

from sparc.client import DecisionError, canonical
from sparc.config import MODELS, Config
from sparc.datasets import HALU_OPTIONS, HALU_URL, load, prepare_confirmation
from sparc.logger import Logger
from sparc.prompts import payload
from sparc.reflection import AUDIT_OPTIONS
from sparc.runner import Experiment


class ReflectionClient(ConfirmationClient):
    def decide(self, request):
        decision, metadata = super().decide(request)
        if set(request["questions"]["result"]["criteria"]) == set(AUDIT_OPTIONS):
            decision.choice = "all_supported"
            decision.probabilities = {
                "all_supported": 0.7,
                "contradicted": 0.2,
                "not_established": 0.1,
            }
            decision.confidence = 0.7
        return decision, metadata


class ReflectionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.samples = [
            {
                "id": f"halu:qa:{position}:{label}",
                "group_id": f"halu:qa:{position}",
                "task": "halu_grounded",
                "state": {
                    "knowledge": f"Evidence {position}",
                    "question": "Question?",
                    "answer": "Candidate alpha" if label == "supported" else "Candidate beta",
                },
                "gold": label,
                "options": HALU_OPTIONS,
            }
            for position in range(2)
            for label in HALU_OPTIONS
        ]
        self.baselines = {
            (sample["id"], model): {
                "status": "ok",
                "choice": "supported",
                "probabilities": {"supported": 0.7, "unsupported": 0.3},
            }
            for sample in self.samples
            for model in MODELS
        }

    def tearDown(self):
        self.temporary.cleanup()

    def test_prompt_change_and_state_change_are_separately_auditable(self):
        sample = self.samples[0]
        old = payload(sample, MODELS[-1], "probability_feedback", self.baselines, 42)
        prompt = payload(sample, MODELS[-1], "reflection_prompt", self.baselines, 42)
        state = payload(sample, MODELS[-1], "reflection_state", self.baselines, 42)
        self.assertEqual(old["state"], prompt["state"])
        self.assertNotEqual(old["questions"], prompt["questions"])
        self.assertEqual(prompt["questions"], state["questions"])
        self.assertEqual(state["state"]["draft_decision"]["choice"], "supported")
        self.assertIn("verification_plan", state["state"])
        self.assertEqual(old["state"]["sample"], state["state"]["sample"])
        self.assertNotIn("gold", json.dumps(state))

    def test_reflection_probability_ablation_changes_only_peer_probabilities(self):
        sample = self.samples[0]
        numeric = payload(sample, MODELS[-1], "reflection_state", self.baselines, 42)
        labels = payload(sample, MODELS[-1], "reflection_labels", self.baselines, 42)
        self.assertEqual(numeric["questions"], labels["questions"])
        self.assertEqual(numeric["state"]["draft_decision"], labels["state"]["draft_decision"])
        for numeric_peer, label_peer in zip(
            numeric["state"]["expert_assessments"], labels["state"]["expert_assessments"]
        ):
            self.assertEqual(
                {key: value for key, value in numeric_peer.items() if key != "probabilities"},
                label_peer,
            )

    def test_evidence_audit_is_blinded_and_refinement_requires_real_audit(self):
        sample = self.samples[0]
        request = payload(sample, MODELS[-1], "evidence_audit", {}, 42)
        self.assertEqual(set(request["questions"]["result"]["criteria"]), set(AUDIT_OPTIONS))
        self.assertNotIn("draft_decision", request["state"])
        self.assertNotIn("expert_assessments", request["state"])
        with self.assertRaises(ValueError):
            payload(sample, MODELS[-1], "audit_reflection", self.baselines, 42)
        audit = {
            sample["id"]: {
                "status": "ok",
                "choice": "contradicted",
                "probabilities": {
                    "all_supported": 0.1,
                    "contradicted": 0.8,
                    "not_established": 0.1,
                },
            }
        }
        refined = payload(sample, MODELS[-1], "audit_reflection", self.baselines, 42, audit)
        direct = payload(sample, MODELS[-1], "reflection_state", self.baselines, 42)
        self.assertEqual(refined["questions"], direct["questions"])
        self.assertEqual(refined["state"]["verification_feedback"]["choice"], "contradicted")
        self.assertNotIn("gold", json.dumps(refined))

    def test_state_reflection_rejects_missing_own_draft(self):
        references = dict(self.baselines)
        del references[(self.samples[0]["id"], MODELS[-1])]
        with self.assertRaises(ValueError):
            payload(self.samples[0], MODELS[-1], "reflection_state", references, 42)
        request = payload(self.samples[0], MODELS[-1], "reflection_prompt", references, 42)
        self.assertNotIn("draft_decision", request["state"])

    def test_failed_evidence_audit_aborts_before_refinement(self):
        class FailingAuditClient(ReflectionClient):
            def decide(self, request):
                if set(request["questions"]["result"]["criteria"]) == set(AUDIT_OPTIONS):
                    raise DecisionError("invalid_response_contract")
                return super().decide(request)

        config = Config("https://example.com/v1", "mock-reflection", workers=1)
        manifest = {
            "schema_version": 1,
            "purpose": "reflection_development",
            "seed": 42,
            "samples": 4,
            "independent_groups": 2,
            "subset_sha256": "mock-subset",
        }
        logger = Logger(self.root / "logs", {}, ())
        experiment = Experiment(
            config,
            logger,
            self.root / "failed-audit",
            self.root / "cache",
            FailingAuditClient(config),
            study="reflection-development",
        )
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(DecisionError):
            experiment.run(self.samples, manifest, 42)
        self.assertEqual(
            {row["method"] for row in experiment.records}, {"baseline", "evidence_audit"}
        )
        metadata = json.loads((self.root / "failed-audit" / "metadata.json").read_bytes())
        self.assertTrue(metadata["interrupted"])

    def test_auxiliary_audit_is_cached_but_not_scored_as_binary_gold(self):
        config = Config("https://example.com/v1", "mock-reflection", workers=1)
        manifest = {
            "schema_version": 1,
            "purpose": "reflection_development",
            "seed": 42,
            "samples": 4,
            "independent_groups": 2,
            "subset_sha256": "mock-subset",
        }
        logger = Logger(self.root / "logs", {}, ())
        for name in ["first", "replay"]:
            client = ReflectionClient(config)
            experiment = Experiment(
                config,
                logger,
                self.root / name,
                self.root / "cache",
                client,
                study="reflection-development",
            )
            with contextlib.redirect_stdout(io.StringIO()):
                metadata = experiment.run(self.samples, manifest, 42)
            self.assertEqual(metadata["records"], 36)
            self.assertEqual(metadata["failures"], 0)
            self.assertEqual(metadata["network_attempts"], 36 if name == "first" else 0)
            metrics = json.loads((self.root / name / "metrics.json").read_bytes())
            self.assertIn("reflection", metrics)
            methods = metrics["tasks"]["halu_grounded"]["models"][MODELS[-1]]
            self.assertNotIn("evidence_audit", methods)
            self.assertEqual(methods["audit_reflection"]["valid"], 4)
            records = [
                json.loads(line)
                for line in (self.root / name / "requests.jsonl").read_bytes().splitlines()
            ]
            audits = [row for row in records if row["method"] == "evidence_audit"]
            self.assertEqual(len(audits), 4)
            self.assertTrue(all(row["choice"] == "all_supported" for row in audits))
            audits_by_id = {row["sample_id"]: row for row in audits}
            for row in records:
                if row["method"] == "audit_reflection":
                    audit = audits_by_id[row["sample_id"]]
                    self.assertEqual(row["audit_request_sha256"], audit["request_sha256"])
                    self.assertEqual(
                        row["request"]["state"]["verification_feedback"]["probabilities"],
                        audit["probabilities"],
                    )

    def test_fresh_set_excludes_multiple_prior_source_pools(self):
        raw_rows = [
            {
                "knowledge": f"Evidence {position}",
                "question": "Question?",
                "right_answer": "Right",
                "hallucinated_answer": "Wrong",
            }
            for position in range(10)
        ]
        raw = b"\n".join(canonical(row) for row in raw_rows) + b"\n"
        raw_file = self.root / "raw.jsonl"
        raw_file.write_bytes(raw)
        prior_directories = []
        for position, purpose in [
            (0, "exploratory_development_pilot"),
            (1, "independent_confirmation"),
        ]:
            directory = self.root / str(position)
            directory.mkdir()
            rows = [dict(row) for row in self.samples if row["group_id"] == f"halu:qa:{position}"]
            data = b"\n".join(canonical(row) for row in rows) + b"\n"
            manifest = {
                "schema_version": 1,
                "purpose": purpose,
                "seed": 42,
                "samples": 2,
                "independent_groups": 1,
                "subset_sha256": hashlib.sha256(data).hexdigest(),
                "sources": [
                    {
                        "dataset": "HaluEval QA",
                        "url": HALU_URL,
                        "sha256": hashlib.sha256(raw).hexdigest(),
                    }
                ],
            }
            (directory / "pilot.jsonl").write_bytes(data)
            (directory / "manifest.json").write_bytes(canonical(manifest))
            prior_directories.append(directory)
        output = self.root / "fresh"
        prepare_confirmation(
            output,
            raw_file,
            prior_directories[0],
            4,
            20261202,
            extra_excluded=(prior_directories[1],),
            purpose="reflection_confirmation",
        )
        samples, manifest = load(output)
        self.assertEqual(manifest["purpose"], "reflection_confirmation")
        self.assertFalse({"halu:qa:0", "halu:qa:1"} & {row["group_id"] for row in samples})
        self.assertEqual(len(manifest["excluded_subsets_sha256"]), 2)


if __name__ == "__main__":
    unittest.main()
