import contextlib
import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from copy import deepcopy
from pathlib import Path
from unittest.mock import MagicMock, patch

from test_confirmation import ConfirmationClient

from sparc.cli import main, parser
from sparc.client import Decision, canonical
from sparc.config import MODELS, Config
from sparc.cross_task import ANLI_OPTIONS, anli_samples, prepare_cross_task
from sparc.datasets import TREC_OPTIONS, download, load, trec_samples
from sparc.logger import Logger
from sparc.prompts import payload
from sparc.runner import Experiment
from sparc.study import Study


class CrossTaskClient(ConfirmationClient):
    def decide(self, request):
        self.budget.reserve(request["model"], len(canonical(request)))
        labels = list(request["questions"]["result"]["criteria"])
        probabilities = {label: 0.3 / (len(labels) - 1) for label in labels}
        probabilities[labels[0]] = 0.7
        return Decision(
            labels[0],
            probabilities,
            0.7,
            {"input_tokens": 10},
            "mock-cross-task",
            None,
            "mock-response",
        ), {"attempts": 1, "latency_seconds": 0.01, "payload_bytes": 100}


class CrossTaskTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.rows = [
            {
                "uid": f"{label}-{position}",
                "context": f"Premise {label} {position}",
                "hypothesis": "A claim.",
                "label": label,
                "reason": "PRIVATE WRITER REASON",
            }
            for label in ("e", "n", "c")
            for position in range(4)
        ]
        self.verifiers = [
            {"uid": row["uid"], "verifier labels": [row["label"], row["label"]]}
            for row in self.rows
        ]
        self.archive = self.root / "anli.zip"
        self.write_archive()
        self.verifier_file = self.root / "verifiers.jsonl"
        self.verifier_file.write_bytes(b"".join(canonical(row) + b"\n" for row in self.verifiers))
        self.trec = self.root / "trec.label"
        self.trec.write_bytes(
            "\n".join(
                f"{label}:x Question {label} {position}?"
                for label in TREC_OPTIONS
                for position in range(4)
            ).encode()
        )
        self.excluded = self.root / "old"
        self.excluded.mkdir()
        old = trec_samples(self.trec.read_bytes(), 1, 42)
        raw = b"".join(canonical(row) + b"\n" for row in old)
        (self.excluded / "pilot.jsonl").write_bytes(raw)
        (self.excluded / "manifest.json").write_bytes(
            canonical(
                {
                    "schema_version": 1,
                    "samples": len(old),
                    "seed": 42,
                    "subset_sha256": hashlib.sha256(raw).hexdigest(),
                    "sources": [],
                }
            )
        )

    def tearDown(self):
        self.temporary.cleanup()

    def write_archive(self):
        with zipfile.ZipFile(self.archive, "w") as archive:
            archive.writestr(
                "anli_v1.0/R3/dev.jsonl", b"".join(canonical(row) + b"\n" for row in self.rows)
            )

    def prepare(self, name="new"):
        return prepare_cross_task(
            self.root / name,
            self.archive,
            self.verifier_file,
            self.trec,
            (self.excluded,),
            1,
            1,
            20261202,
        )

    def test_verified_sampling_is_reproducible_and_hides_reason_and_labels(self):
        selected = anli_samples(self.archive.read_bytes(), self.verifier_file.read_bytes(), 1, 42)
        self.assertEqual(
            selected,
            anli_samples(self.archive.read_bytes(), self.verifier_file.read_bytes(), 1, 42),
        )
        self.assertEqual({row["gold"] for row in selected}, set(ANLI_OPTIONS))
        self.assertEqual(len({row["group_id"] for row in selected}), 3)
        for sample in selected:
            request = payload(sample, MODELS[-1], "baseline", {}, 42)
            self.assertNotIn("PRIVATE WRITER REASON", json.dumps(request))
            self.assertNotIn("uid", json.dumps(request))
            self.assertNotIn("gold", json.dumps(request))

    def test_missing_or_disagreeing_verifier_support_is_rejected(self):
        invalid = deepcopy(self.verifiers)
        invalid[0]["verifier labels"] = ["c", "n"]
        with self.assertRaises(ValueError):
            anli_samples(
                self.archive.read_bytes(),
                b"".join(canonical(row) + b"\n" for row in invalid),
                1,
                42,
            )

    def test_missing_official_context_is_rejected_instead_of_using_the_readme_alias(self):
        self.rows[0]["premise"] = self.rows[0].pop("context")
        self.write_archive()
        with self.assertRaises(ValueError):
            anli_samples(self.archive.read_bytes(), self.verifier_file.read_bytes(), 1, 42)

    def test_invalid_archive_or_missing_split_is_rejected_before_sampling(self):
        with self.assertRaises(ValueError):
            anli_samples(b"not a zip", self.verifier_file.read_bytes(), 1, 42)
        with zipfile.ZipFile(self.archive, "w") as archive:
            archive.writestr("unexpected.jsonl", b"{}")
        with self.assertRaises(ValueError):
            anli_samples(self.archive.read_bytes(), self.verifier_file.read_bytes(), 1, 42)

    def test_duplicate_uid_and_duplicate_premise_are_not_independent_samples(self):
        self.rows.append(dict(self.rows[0]))
        self.write_archive()
        with self.assertRaises(ValueError):
            anli_samples(self.archive.read_bytes(), self.verifier_file.read_bytes(), 1, 42)
        self.rows.pop()
        self.rows[1]["context"] = self.rows[0]["context"]
        self.write_archive()
        selected = anli_samples(self.archive.read_bytes(), self.verifier_file.read_bytes(), 3, 42)
        self.assertEqual(len({row["group_id"] for row in selected}), 9)

    def test_prepare_excludes_observed_trec_by_text_and_preserves_source_hashes(self):
        first = self.prepare()
        second = self.prepare("second")
        self.assertEqual(first["subset_sha256"], second["subset_sha256"])
        selected, _ = load(self.root / "new")
        old, _ = load(self.excluded)
        self.assertFalse(
            {row["state"].get("question") for row in selected}
            & {row["state"].get("question") for row in old}
        )
        self.assertEqual(first["independent_groups"], 9)
        self.assertEqual(
            first["sources"][0]["sha256"], hashlib.sha256(self.archive.read_bytes()).hexdigest()
        )
        with self.assertRaises(ValueError):
            self.prepare()

    def test_new_profile_requires_purpose_task_and_complete_unique_groups(self):
        manifest = self.prepare()
        samples, _ = load(self.root / "new")
        Study.named("cross-task-confidence").validate(samples, manifest)
        with self.assertRaises(ValueError):
            Study.named("pilot").validate(samples, manifest)
        changed = deepcopy(samples)
        changed[1]["group_id"] = changed[0]["group_id"]
        with self.assertRaises(ValueError):
            Study.named("cross-task-confidence").validate(changed, manifest)

    def test_prompt_ablation_only_removes_state_and_treatments_only_change_peer_numbers(self):
        self.prepare()
        samples, _ = load(self.root / "new")
        for sample in samples:
            probabilities = {
                label: 0.3 / (len(sample["options"]) - 1) for label in sample["options"]
            }
            choice = next(iter(sample["options"]))
            probabilities[choice] = 0.7
            baselines = {
                (sample["id"], model): {
                    "status": "ok",
                    "choice": choice,
                    "probabilities": probabilities,
                }
                for model in MODELS
            }
            prompt = payload(sample, MODELS[-1], "reflection_prompt", baselines, 42)
            state = payload(sample, MODELS[-1], "reflection_state", baselines, 42)
            self.assertEqual(prompt["questions"], state["questions"])
            self.assertNotIn("draft_decision", prompt["state"])
            self.assertNotIn("factuality judgment", prompt["questions"]["result"]["instructions"])
            for method in ("soft_prompt", "sharp_prompt"):
                revised = payload(sample, MODELS[-1], method, baselines, 42)
                self.assertEqual(revised["questions"], prompt["questions"])
                for original, expert in zip(
                    prompt["state"]["expert_assessments"], revised["state"]["expert_assessments"]
                ):
                    expert["probabilities"] = original["probabilities"]
                self.assertEqual(revised, prompt)

    def test_bounded_archive_download_does_not_raise_the_legacy_default_limit(self):
        response = MagicMock()
        response.__enter__.return_value.read.return_value = b"12345"
        response.__enter__.return_value.headers.get.return_value = "5"
        with patch("urllib.request.urlopen", return_value=response):
            self.assertEqual(
                download("https://example.com/archive", self.root / "download", max_bytes=8),
                b"12345",
            )
        response.__enter__.return_value.read.assert_called_once_with(9)

    def test_cli_prepares_offline_without_api_configuration_and_accepts_the_run_profile(self):
        with patch("os.environ", {}), contextlib.redirect_stdout(io.StringIO()):
            result = main(
                [
                    "--log-dir",
                    str(self.root / "cli-logs"),
                    "prepare-cross-task",
                    "--data-dir",
                    str(self.root / "cli-data"),
                    "--anli-archive",
                    str(self.archive),
                    "--verifier-labels",
                    str(self.verifier_file),
                    "--trec-file",
                    str(self.trec),
                    "--exclude-data",
                    str(self.excluded),
                    "--anli-per-class",
                    "1",
                    "--trec-per-class",
                    "1",
                ]
            )
        self.assertEqual(result, 0)
        arguments = parser().parse_args(["run", "--study", "cross-task-confidence"])
        self.assertEqual(arguments.study, "cross-task-confidence")

    def test_multitask_mock_run_and_replay_report_task_specific_interactions(self):
        manifest = self.prepare()
        samples, _ = load(self.root / "new")
        config = Config("https://example.com/v1", "mock-cross-task", workers=1)
        for name in ("first", "replay"):
            experiment = Experiment(
                config,
                Logger(self.root / "logs", {}, ()),
                self.root / name,
                self.root / "cache",
                CrossTaskClient(config),
                study="cross-task-confidence",
            )
            with contextlib.redirect_stdout(io.StringIO()):
                metadata = experiment.run(samples, manifest, 20261202)
            self.assertEqual(metadata["records"], 126)
            self.assertEqual(metadata["failures"], 0)
            self.assertEqual(metadata["network_attempts"], 126 if name == "first" else 0)
        first = (self.root / "first/metrics.json").read_bytes()
        self.assertEqual(first, (self.root / "replay/metrics.json").read_bytes())
        metrics = json.loads(first)
        self.assertNotIn("confidence_intervention", metrics)
        self.assertEqual(
            set(metrics["confidence_intervention_by_task"]), {"anli_nli", "trec_coarse"}
        )
        for result in metrics["confidence_intervention_by_task"].values():
            self.assertIn("brier_state_minus_prompt_interaction", result["effects"])
