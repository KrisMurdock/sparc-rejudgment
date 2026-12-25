import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock, patch

from sparc.config import MODELS
from sparc.datasets import TREC_OPTIONS, download, halu_samples, prepare, trec_samples
from sparc.prompts import payload


class DatasetTests(unittest.TestCase):
    def test_trec_mirrors_have_distinct_cache_paths_and_provenance(self):
        trec = "\n".join(f"{label}:x Question?" for label in TREC_OPTIONS).encode()
        halu = json.dumps(
            {"knowledge": "k", "question": "q", "right_answer": "r", "hallucinated_answer": "h"}
        ).encode()
        with tempfile.TemporaryDirectory() as directory:
            with patch("sparc.datasets.download", side_effect=[trec, halu, trec, halu]) as mock:
                first = prepare(Path(directory), 1, 1, 42, "https://example.com/first")
                second = prepare(Path(directory), 1, 1, 42, "https://example.com/second")
            self.assertNotEqual(mock.call_args_list[0].args[1], mock.call_args_list[2].args[1])
            self.assertNotEqual(first["sources"][0]["url"], second["sources"][0]["url"])

    def test_public_download_retries_a_transient_failure(self):
        response = MagicMock()
        response.__enter__.return_value.read.return_value = b"public dataset"
        response.__enter__.return_value.headers.get.return_value = None
        with tempfile.TemporaryDirectory() as directory:
            with patch(
                "urllib.request.urlopen", side_effect=[urllib.error.URLError("reset"), response]
            ):
                self.assertEqual(
                    download("https://example.com/data", Path(directory) / "data"),
                    b"public dataset",
                )

    def test_truncated_download_is_not_cached(self):
        response = MagicMock()
        response.__enter__.return_value.read.return_value = b"partial"
        response.__enter__.return_value.headers.get.return_value = "100"
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "data"
            with (
                patch("urllib.request.urlopen", return_value=response),
                self.assertRaises(ValueError),
            ):
                download("https://example.com/data", target)
            self.assertFalse(target.exists())

    def test_stratified_trec_is_reproducible(self):
        raw = "\n".join(
            f"{label}:x Question {position}?" for label in TREC_OPTIONS for position in range(3)
        ).encode()
        samples = trec_samples(raw, 2, 42)
        self.assertEqual(len(samples), 12)
        self.assertEqual(samples, trec_samples(raw, 2, 42))
        self.assertEqual(len({row["group_id"] for row in samples}), 12)

    def test_halu_pair_remains_one_group(self):
        raw = json.dumps(
            {
                "knowledge": "evidence",
                "question": "question",
                "right_answer": "right",
                "hallucinated_answer": "wrong",
            }
        ).encode()
        samples = halu_samples(raw, 1, 42)
        self.assertEqual(len(samples), 2)
        self.assertEqual(samples[0]["group_id"], samples[1]["group_id"])
        self.assertEqual({row["gold"] for row in samples}, {"supported", "unsupported"})

    def test_feedback_has_no_gold_or_provider_identity(self):
        sample = {
            "id": "sample",
            "task": "trec_coarse",
            "state": {"question": "Where?"},
            "options": TREC_OPTIONS,
            "gold": "LOC",
        }
        baselines = {
            (sample["id"], model): {
                "status": "ok",
                "choice": "LOC",
                "probabilities": {label: 1 / 6 for label in TREC_OPTIONS},
            }
            for model in MODELS
        }
        numeric = payload(sample, MODELS[0], "probability_feedback", baselines, 42)
        labels = payload(sample, MODELS[0], "label_feedback", baselines, 42)
        self.assertNotIn("gold", json.dumps(numeric))
        self.assertNotIn("right_answer", json.dumps(numeric))
        self.assertNotIn("model", json.dumps(numeric["state"]))
        self.assertEqual(numeric["questions"], labels["questions"])
        self.assertIn("probabilities", numeric["state"]["expert_assessments"][0])
        self.assertNotIn("probabilities", labels["state"]["expert_assessments"][0])


if __name__ == "__main__":
    unittest.main()
