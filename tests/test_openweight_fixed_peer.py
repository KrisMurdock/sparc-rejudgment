import copy
import json
import math
import unittest
from types import SimpleNamespace

from sparc.config import MODELS
from sparc.conll_study.openweight_fixed_peer import build_plan
from sparc.openweight_client import (
    LogprobContractError,
    OpenWeightClient,
    decode_logprobs,
    response_model_matches,
)


class LogprobContractTests(unittest.TestCase):
    def setUp(self):
        self.response = {
            "choices": [
                {
                    "message": {"content": "A"},
                    "logprobs": {
                        "content": [
                            {
                                "token": "A",
                                "top_logprobs": [
                                    {"token": "A", "logprob": -0.1},
                                    {"token": "B", "logprob": -1.1},
                                    {"token": "C", "logprob": -2.1},
                                ],
                            }
                        ]
                    },
                }
            ],
            "model": "qwen3.5-27b",
            "usage": {"prompt_tokens": 100, "completion_tokens": 1},
        }

    def test_normalizes_only_three_complete_option_logprobs(self):
        result = decode_logprobs(self.response)
        self.assertEqual(result["choice"], "entailment")
        self.assertEqual(set(result["probabilities"]), {"entailment", "neutral", "contradiction"})
        self.assertAlmostEqual(sum(result["probabilities"].values()), 1)
        self.assertAlmostEqual(
            result["probabilities"]["entailment"],
            1 / (1 + math.exp(-1) + math.exp(-2)),
        )

    def test_rejects_missing_or_duplicate_option(self):
        for replacement in (
            [{"token": "A", "logprob": -0.1}, {"token": "B", "logprob": -1.1}],
            [
                {"token": "A", "logprob": -0.1},
                {"token": "B", "logprob": -1.1},
                {"token": "B", "logprob": -1.2},
                {"token": "C", "logprob": -2.1},
            ],
        ):
            response = copy.deepcopy(self.response)
            response["choices"][0]["logprobs"]["content"][0]["top_logprobs"] = replacement
            with self.assertRaises(LogprobContractError):
                decode_logprobs(response)

    def test_rejects_whitespace_multitoken_and_hidden_reasoning(self):
        for change in (
            "whitespace",
            "multitoken",
            "reasoning",
            "visible_reasoning",
            "usage_count",
            "bool_count",
        ):
            response = copy.deepcopy(self.response)
            if change == "whitespace":
                response["choices"][0]["message"]["content"] = " A"
            elif change == "multitoken":
                response["choices"][0]["logprobs"]["content"].append(
                    {"token": "B", "top_logprobs": []}
                )
            elif change == "reasoning":
                response["usage"]["completion_tokens_details"] = {"reasoning_tokens": 1}
            elif change == "visible_reasoning":
                response["choices"][0]["message"]["reasoning_content"] = "thinking"
            elif change == "usage_count":
                response["usage"]["completion_tokens"] = 2
            else:
                response["usage"]["completion_tokens"] = True
            with self.assertRaises(LogprobContractError):
                decode_logprobs(response)

    def test_client_rejects_gateway_model_substitution(self):
        client = object.__new__(OpenWeightClient)
        response = SimpleNamespace(model_dump=lambda **_: self.response)
        client.client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: response))
        )
        with self.assertRaisesRegex(LogprobContractError, "response_model_mismatch") as caught:
            client.complete({"model": "qwen3.8-27b"})
        self.assertEqual(caught.exception.audit["response_model"], "qwen3.5-27b")
        self.assertTrue(response_model_matches("yealink/qwen3.8-27b", "qwen3.8-27b"))
        self.assertFalse(response_model_matches("volcengine/deepseek-v3.2", "deepseek-v4-flash"))


class FixedPeerPlanTests(unittest.TestCase):
    def test_balanced_selection_and_identical_no_peer_repeat(self):
        samples, records = [], []
        patterns = (
            ("contradiction", "contradiction"),
            ("entailment", "entailment"),
            ("entailment", "neutral"),
            ("neutral", "neutral"),
        )
        labels = ("entailment", "neutral", "contradiction")
        for pattern_id, pattern in enumerate(patterns):
            for pair_id in range(30):
                group_id = f"pair:{pattern_id}:{pair_id}"
                for direction, gold in enumerate(pattern):
                    sample_id = f"{group_id}:{direction}"
                    samples.append(
                        {
                            "id": sample_id,
                            "group_id": group_id,
                            "gold": gold,
                            "options": {label: label for label in labels},
                            "state": {"premise": "A source.", "hypothesis": "A claim."},
                        }
                    )
                    for model in MODELS:
                        records.append(
                            {
                                "sample_id": sample_id,
                                "model": model,
                                "method": "baseline",
                                "replicate": 1,
                                "status": "ok",
                                "choice": "neutral",
                                "probabilities": {
                                    "entailment": 0.1,
                                    "neutral": 0.8,
                                    "contradiction": 0.1,
                                },
                                "request_sha256": "a" * 64,
                            }
                        )
        summary, raw = build_plan(samples, records, expected_hash=None)
        self.assertEqual(summary["selected_pairs"], 120)
        self.assertEqual(summary["planned_completions"], 2880)
        rows = [json.loads(line) for line in raw.splitlines()]
        by_condition = {
            row["condition"]: row
            for row in rows
            if row["sample_id"] == samples[0]["id"]
            and row["model"] == summary["candidate_models"][0]
            and row["peer_set"] in (None, "AD")
        }
        self.assertEqual(
            by_condition["baseline"]["request_sha256"],
            by_condition["independent_repeat"]["request_sha256"],
        )
        self.assertNotIn('"gold"', json.dumps(by_condition["probability_feedback"]["request"]))
        label_prompt = by_condition["label_feedback"]["request"]["messages"][1]["content"]
        probability_prompt = by_condition["probability_feedback"]["request"]["messages"][1][
            "content"
        ]
        self.assertNotIn("probabilities", label_prompt)
        self.assertIn("probabilities", probability_prompt)
        with self.assertRaisesRegex(ValueError, "Duplicate historical peer"):
            build_plan(samples, records + [records[0]], expected_hash=None)
        invalid = copy.deepcopy(records)
        invalid[0]["probabilities"]["entailment"] = -0.1
        with self.assertRaisesRegex(ValueError, "Invalid frozen peer vector"):
            build_plan(samples, invalid, expected_hash=None)

    def test_fails_if_a_historical_peer_is_missing(self):
        with self.assertRaises(ValueError):
            build_plan([], [], expected_hash=None)


if __name__ == "__main__":
    unittest.main()
