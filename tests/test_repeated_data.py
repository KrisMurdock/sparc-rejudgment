import contextlib
import hashlib
import io
import unittest
import zipfile
from collections import Counter
from unittest.mock import patch

import test_cross_task

from sparc.cli import main
from sparc.client import canonical
from sparc.cross_task import anli_samples, prepare_cross_task
from sparc.datasets import load
from sparc.study import Study


class RepeatedDataTests(unittest.TestCase):
    def setUp(self):
        self.fixture = test_cross_task.CrossTaskTests()
        self.fixture.setUp()
        for name in ("root", "archive", "verifier_file", "trec", "excluded", "rows"):
            setattr(self, name, getattr(self.fixture, name))
        with zipfile.ZipFile(self.archive, "a") as archive:
            archive.writestr(
                "anli_v1.0/R3/test.jsonl",
                b"".join(canonical(row) + b"\n" for row in self.rows),
            )

    def tearDown(self):
        self.fixture.tearDown()

    def test_test_split_is_explicit_and_verified(self):
        selected = anli_samples(
            self.archive.read_bytes(), self.verifier_file.read_bytes(), 1, 42, split="test"
        )
        self.assertEqual(len(selected), 3)
        with self.assertRaises(ValueError):
            anli_samples(
                self.archive.read_bytes(), self.verifier_file.read_bytes(), 1, 42, split="train"
            )

    def test_repeated_manifest_has_test_provenance_and_guard(self):
        directory = self.root / "repeated"
        manifest = prepare_cross_task(
            directory,
            self.archive,
            self.verifier_file,
            self.trec,
            (self.excluded,),
            1,
            1,
            2026120202,
            split="test",
            purpose="repeated_pipeline_confirmation",
        )
        samples, checked = load(directory)
        self.assertEqual(manifest, checked)
        self.assertEqual(manifest["sources"][0]["split"], "R3/test")
        self.assertEqual(manifest["sources"][0]["member"], "anli_v1.0/R3/test.jsonl")
        self.assertEqual(
            manifest["subset_sha256"],
            hashlib.sha256((directory / "pilot.jsonl").read_bytes()).hexdigest(),
        )
        self.assertEqual(Counter(row["task"] for row in samples), {"anli_nli": 3, "trec_coarse": 6})
        Study.named("repeated-pipeline").validate(samples, manifest)
        with self.assertRaises(ValueError):
            Study.named("pilot").validate(samples, manifest)
        manifest["purpose"] = "proposed_repeated_pipeline_unapproved_no_model_calls"
        with self.assertRaises(ValueError):
            Study.named("pilot").validate(samples, manifest)

    def test_nonbalanced_repeated_data_rejected(self):
        samples = anli_samples(self.archive.read_bytes(), self.verifier_file.read_bytes(), 1, 42)
        manifest = {
            "purpose": "repeated_pipeline_confirmation",
            "samples": 3,
            "independent_groups": 3,
            "task_counts": {"anli_nli": 3},
        }
        with self.assertRaises(ValueError):
            Study.named("repeated-pipeline").validate(samples, manifest)

    def test_local_prepare_cli_does_not_download_or_overwrite(self):
        directory = self.root / "cli-repeated"
        arguments = [
            "--log-dir",
            str(self.root / "cli-logs"),
            "prepare-repeated",
            "--data-dir",
            str(directory),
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
        with (
            patch("sparc.cli.download", side_effect=AssertionError("local files only")),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(main(arguments), 0)
            self.assertEqual(main(arguments), 1)
        samples, manifest = load(directory)
        self.assertEqual(len(samples), 9)
        self.assertEqual(manifest["sources"][0]["split"], "R3/test")


if __name__ == "__main__":
    unittest.main()
