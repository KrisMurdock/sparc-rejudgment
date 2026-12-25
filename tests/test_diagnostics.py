import contextlib
import hashlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_confirmation import ConfirmationClient

from sparc.cli import main
from sparc.client import canonical
from sparc.confidence import analysis, intervened_references
from sparc.config import MODELS, Config
from sparc.datasets import HALU_OPTIONS, prepare_reflection_development
from sparc.diagnostics import (
    clustered_effect,
    compare,
    diagnose,
    observation,
    peer_stratum,
    summarize,
)
from sparc.logger import Logger
from sparc.prompts import payload
from sparc.runner import Experiment


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.samples = [
            {
                "id": f"halu:{position}:{label}",
                "group_id": f"halu:{position}",
                "task": "halu_grounded",
                "state": {
                    "knowledge": f"Evidence {position}",
                    "question": "Question",
                    "answer": label,
                },
                "gold": label,
                "options": HALU_OPTIONS,
            }
            for position in range(2)
            for label in HALU_OPTIONS
        ]
        self.baselines = {
            (sample["id"], model): self.record(sample, 0.7, model)
            for sample in self.samples
            for model in MODELS
        }

    def tearDown(self):
        self.temporary.cleanup()

    def record(self, sample, support_probability, model=MODELS[-1], method="baseline"):
        return {
            "sample_id": sample["id"],
            "group_id": sample["group_id"],
            "task": sample["task"],
            "status": "ok",
            "model": model,
            "method": method,
            "choice": "supported" if support_probability >= 0.5 else "unsupported",
            "probabilities": {
                "supported": support_probability,
                "unsupported": 1 - support_probability,
            },
        }

    def test_high_confidence_error_uses_all_sample_denominator(self):
        observed = [
            observation(self.samples[0], self.record(self.samples[0], 0.1)),
            observation(self.samples[1], self.record(self.samples[1], 0.05)),
            observation(self.samples[2], {"status": "error"}),
        ]
        result = summarize(observed)
        self.assertEqual(result["valid"], 2)
        self.assertEqual(result["wrong_valid"], 1)
        self.assertAlmostEqual(result["wrong_confidence_mean"], 0.9)
        self.assertEqual(result["high_confidence_errors"], 1)
        self.assertAlmostEqual(result["high_confidence_error_rate"], 1 / 3)

    def test_zero_gold_probability_is_finite_and_floor_sensitive(self):
        result = summarize([observation(self.samples[0], self.record(self.samples[0], 0))])
        self.assertEqual(result["zero_gold_probability"], 1)
        self.assertAlmostEqual(result["nll_floors"]["1e-15"], -math.log(1e-15))
        self.assertAlmostEqual(result["nll_floors"]["0.001"], -math.log(0.001))

    def test_paired_events_separate_new_harm_from_same_wrong_confidence(self):
        before = [
            observation(self.samples[0], self.record(self.samples[0], 0.4)),
            observation(self.samples[2], self.record(self.samples[2], 0.8)),
        ]
        after = [
            observation(self.samples[0], self.record(self.samples[0], 0.05)),
            observation(self.samples[2], self.record(self.samples[2], 0.05)),
        ]
        result = compare(before, after, 42)
        self.assertEqual(result["harmed"], 1)
        self.assertEqual(result["corrected"], 0)
        self.assertEqual(result["unchanged_wrong_confidence_increased"], 1)
        self.assertEqual(result["effects"]["high_confidence_error_rate"]["delta"], 1)

    def test_clustered_effect_weights_source_pairs_and_is_reproducible(self):
        values = [
            {"group_id": "paired", "brier": 2},
            {"group_id": "paired", "brier": 2},
            {"group_id": "single", "brier": 0},
        ]
        result = clustered_effect(values, 42)
        self.assertAlmostEqual(result["effects"]["brier"]["delta"], 4 / 3)
        self.assertEqual(result["source_groups"], 2)
        self.assertEqual(result, clustered_effect(values, 42))

    def test_peer_strata_use_gold_only_in_analysis(self):
        self.assertEqual(peer_stratum(self.samples[0], self.baselines, MODELS[-1]), "both_correct")
        self.assertEqual(
            peer_stratum(self.samples[1], self.baselines, MODELS[-1]), "both_wrong_agree"
        )
        changed = dict(self.baselines)
        changed[self.samples[0]["id"], MODELS[0]] = self.record(self.samples[0], 0.1, MODELS[0])
        self.assertEqual(peer_stratum(self.samples[0], changed, MODELS[-1]), "one_correct")

    def test_intervention_preserves_own_draft_classes_and_only_changes_peer_numbers(self):
        sample = self.samples[0]
        for base_method, soft_method, sharp_method in [
            ("probability_feedback", "soft_legacy", "sharp_legacy"),
            ("reflection_state", "soft_state", "sharp_state"),
        ]:
            original = payload(sample, MODELS[-1], base_method, self.baselines, 42)
            for method in [soft_method, sharp_method]:
                request = payload(sample, MODELS[-1], method, self.baselines, 42)
                self.assertEqual(original["questions"], request["questions"])
                for key in set(original["state"]) - {"expert_assessments"}:
                    self.assertEqual(original["state"][key], request["state"][key])
                for previous, revised in zip(
                    original["state"]["expert_assessments"], request["state"]["expert_assessments"]
                ):
                    self.assertEqual(previous["choice"], revised["choice"])
                    self.assertEqual(previous["expert"], revised["expert"])
                    self.assertNotEqual(previous["probabilities"], revised["probabilities"])
                    self.assertAlmostEqual(sum(revised["probabilities"].values()), 1)
                self.assertNotIn("gold", json.dumps(request))
        self.assertEqual(self.baselines[sample["id"], MODELS[0]]["probabilities"]["supported"], 0.7)

    def test_one_hot_softening_changes_certainty_without_changing_choice(self):
        baselines = dict(self.baselines)
        baselines[self.samples[0]["id"], MODELS[0]] = self.record(self.samples[0], 1, MODELS[0])
        softened = intervened_references(baselines, MODELS[-1], "soft")
        row = softened[self.samples[0]["id"], MODELS[0]]
        self.assertEqual(row["choice"], "supported")
        self.assertEqual(row["probabilities"], {"supported": 0.625, "unsupported": 0.375})
        self.assertEqual(
            softened[self.samples[0]["id"], MODELS[-1]],
            baselines[self.samples[0]["id"], MODELS[-1]],
        )

    def test_malformed_peer_probabilities_are_not_silently_normalized(self):
        baselines = dict(self.baselines)
        for invalid in [float("nan"), -0.1, True, 1.2]:
            row = self.record(self.samples[0], 0.7, MODELS[0])
            row["probabilities"]["supported"] = invalid
            baselines[self.samples[0]["id"], MODELS[0]] = row
            with self.assertRaises(ValueError):
                intervened_references(baselines, MODELS[-1], "soft")

    def test_observed_samples_cannot_be_declared_independent_confirmation(self):
        with self.assertRaises(ValueError):
            prepare_reflection_development(
                self.root / "output", self.root / "missing-pilot", "independent_confirmation"
            )
        self.assertFalse((self.root / "output").exists())

    def test_brier_interaction_detects_state_amplification(self):
        sample = self.samples[0]
        records = [
            self.record(sample, probability, method=method)
            for method, probability in [
                ("soft_legacy", 0.8),
                ("sharp_legacy", 0.8),
                ("soft_state", 0.8),
                ("sharp_state", 0.05),
            ]
        ]
        result = analysis([sample], records, 42)
        self.assertEqual(result["primary"], "brier_interaction")
        self.assertAlmostEqual(result["effects"]["brier_interaction"]["delta"], 1.725)
        self.assertEqual(result["effects"]["high_confidence_error_interaction"]["delta"], 1)
        self.assertEqual(analysis([sample], records[:-1], 42)["paired_samples"], 0)

    def test_duplicate_records_are_rejected(self):
        records = list(self.baselines.values())
        with self.assertRaises(ValueError):
            diagnose(self.samples, records + [records[0]], 42)

    def test_mechanism_mock_run_replay_and_offline_cli_need_no_api_configuration(self):
        config = Config("https://example.com/v1", "mock-mechanism", workers=1)
        raw = b"".join(canonical(row) + b"\n" for row in self.samples)
        manifest = {
            "schema_version": 1,
            "purpose": "confidence_mechanism_exploration",
            "seed": 42,
            "samples": 4,
            "independent_groups": 2,
            "subset_sha256": hashlib.sha256(raw).hexdigest(),
        }
        data = self.root / "data"
        data.mkdir()
        (data / "pilot.jsonl").write_bytes(raw)
        (data / "manifest.json").write_bytes(canonical(manifest))
        for name in ["first", "replay"]:
            experiment = Experiment(
                config,
                Logger(self.root / "logs", {}, ()),
                self.root / name,
                self.root / "cache",
                ConfirmationClient(config),
                study="confidence-mechanism",
            )
            with contextlib.redirect_stdout(io.StringIO()):
                metadata = experiment.run(self.samples, manifest, 42)
            self.assertEqual(metadata["records"], 36)
            self.assertEqual(metadata["failures"], 0)
            self.assertEqual(metadata["network_attempts"], 36 if name == "first" else 0)
        arguments = [
            "--log-dir",
            str(self.root / "logs"),
            "diagnose",
            "--data-dir",
            str(data),
            "--run-dir",
            str(self.root / "first"),
            "--output-dir",
            str(self.root / "diagnostics"),
        ]
        with (
            patch(
                "sparc.cli.Config.load",
                side_effect=AssertionError("Offline diagnostics must not configure a client"),
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(main(arguments), 0)
            self.assertEqual(main(arguments), 1)
        result = json.loads((self.root / "diagnostics" / "diagnostics.json").read_bytes())
        self.assertTrue(result["post_hoc"])
        metadata["interrupted"] = True
        (self.root / "first" / "metadata.json").write_bytes(canonical(metadata))
        arguments[-1] = str(self.root / "bad-diagnostics")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(arguments), 1)
        self.assertFalse((self.root / "bad-diagnostics").exists())


if __name__ == "__main__":
    unittest.main()
