import unittest
from copy import deepcopy

from sparc.client import DecisionError
from sparc.config import MODELS
from sparc.datasets import ANLI_OPTIONS, TREC_OPTIONS
from sparc.repeated_metrics import analyze, normalized_observation, paired_effect
from sparc.study import REPEATED_METHODS


def fixtures(per_class=1):
    samples, records = [], []
    for task, options in (("anli_nli", ANLI_OPTIONS), ("trec_coarse", TREC_OPTIONS)):
        for label in options:
            for position in range(per_class):
                identity = f"{task}:{label}:{position}"
                sample = {
                    "id": identity,
                    "group_id": identity,
                    "task": task,
                    "gold": label,
                    "state": (
                        {"premise": f"Public premise {len(samples)}.", "hypothesis": "A claim."}
                        if task == "anli_nli"
                        else {"question": f"Public question {len(samples)}?"}
                    ),
                    "options": options,
                }
                samples.append(sample)
                for replicate in (1, 2):
                    for model in MODELS:
                        methods = ("baseline",) + (REPEATED_METHODS if model == MODELS[-1] else ())
                        for method in methods:
                            probabilities = {option: 0.2 / (len(options) - 1) for option in options}
                            probabilities[label] = 0.8
                            records.append(
                                {
                                    "schema_version": 2,
                                    "sample_id": identity,
                                    "group_id": identity,
                                    "task": task,
                                    "replicate": replicate,
                                    "model": model,
                                    "method": method,
                                    "status": "ok",
                                    "choice": label,
                                    "probabilities": probabilities,
                                    "response_sha256": "mock-same-response",
                                    "request_sha256": "mock-same-request",
                                }
                            )
    return samples, records


class RepeatedMetricsTests(unittest.TestCase):
    def setUp(self):
        self.samples, self.records = fixtures()

    def test_all_methods_and_replicate_scores_present(self):
        result = analyze(self.samples, self.records, 42, bootstrap_draws=80)
        self.assertEqual(result["planned_records"], 108)
        for task in result["tasks"].values():
            self.assertEqual(task["primary"]["complete_source_groups"], task["source_groups"])
            self.assertEqual(task["primary"]["effects"]["brier"]["delta"], 0)
            self.assertEqual(task["scores"]["peer_average"]["accuracy"], 1)
            self.assertEqual(set(task["per_replicate"]), {"1", "2"})
            self.assertEqual(
                set(task["scores"]),
                {"peer_average", *REPEATED_METHODS, *("baseline:" + model for model in MODELS)},
            )

    def test_duplicate_replicate_identity_rejected(self):
        with self.assertRaises(ValueError):
            analyze(self.samples, self.records + self.records[:1], 42, bootstrap_draws=80)

    def test_foreign_replicate_or_group_rejected(self):
        for field, value in (("replicate", 3), ("group_id", "foreign"), ("method", "soft_state")):
            records = deepcopy(self.records)
            records[0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                analyze(self.samples, records, 42, bootstrap_draws=80)

    def test_normalization_keeps_choice_and_rejects_invalid_raw_mass(self):
        sample = self.samples[0]
        row = {
            "status": "ok",
            "choice": sample["gold"],
            "probabilities": {label: 0.333 for label in sample["options"]},
        }
        observed = normalized_observation(sample, row)
        self.assertAlmostEqual(sum(observed["probabilities"].values()), 1)
        self.assertEqual(observed["choice"], row["choice"])
        row["probabilities"] = {label: 0.1 for label in sample["options"]}
        with self.assertRaises(DecisionError):
            normalized_observation(sample, row)

    def test_missing_body_hash_is_unknown_not_identical(self):
        records = deepcopy(self.records)
        for row in records:
            row.pop("response_sha256")
        result = analyze(self.samples, records, 42, bootstrap_draws=80)
        self.assertIsNone(
            result["tasks"]["anli_nli"]["variability"]["probability_feedback"][
                "identical_response_body_hash_rate"
            ]
        )

    def test_secondary_probability_risk_and_nll_differences_present(self):
        result = analyze(self.samples, self.records, 42, bootstrap_draws=80)
        comparison = result["tasks"]["anli_nli"]["secondary_exploratory"][
            "reflection_state_minus_reflection_labels"
        ]
        self.assertIn("high_confidence_error_rate", comparison["effects"])
        self.assertIn("nll_1e-15", comparison["effects"])

    def test_brier_averages_losses_not_probabilities(self):
        sample = self.samples[0]
        before, after = {}, {}
        other = next(label for label in sample["options"] if label != sample["gold"])
        for replicate in (1, 2):
            reference = {label: 0.0 for label in sample["options"]}
            reference[sample["gold"]] = 1
            prediction = dict(reference)
            if replicate == 2:
                prediction[sample["gold"]], prediction[other] = 0, 1
            before[(sample["id"], replicate)] = normalized_observation(
                sample, {"status": "ok", "choice": sample["gold"], "probabilities": reference}
            )
            after[(sample["id"], replicate)] = normalized_observation(
                sample,
                {
                    "status": "ok",
                    "choice": max(prediction, key=prediction.get),
                    "probabilities": prediction,
                },
            )
        effect = paired_effect([sample], before, after, 42, draws=80)
        self.assertEqual(effect["effects"]["brier"]["delta"], 1)
        self.assertEqual(effect["complete_source_groups"], 1)
        self.assertEqual(effect["paired_valid_replicates"], 2)

    def test_opposite_repeats_do_not_create_independent_precision(self):
        sample = self.samples[0]
        before, after = {}, {}
        for replicate, difference in ((1, -1), (2, 1)):
            before[(sample["id"], replicate)] = {"valid": True, "brier": 1}
            after[(sample["id"], replicate)] = {"valid": True, "brier": 1 + difference}
        effect = paired_effect([sample], before, after, 42, draws=80)
        self.assertEqual(effect["effects"]["brier"]["cluster_bootstrap_interval"], [0, 0])

    def test_missing_replicate_has_partial_information_bounds(self):
        sample = self.samples[0]
        before = {
            (sample["id"], 1): {"valid": True, "brier": 0},
            (sample["id"], 2): {"valid": True, "brier": 0},
        }
        after = {
            (sample["id"], 1): {"valid": True, "brier": 1},
            (sample["id"], 2): {"valid": False},
        }
        effect = paired_effect([sample], before, after, 42, draws=80)
        self.assertEqual(effect["complete_source_groups"], 0)
        self.assertIsNone(effect["effects"]["brier"]["delta"])
        self.assertEqual(effect["all_planned_brier_missing_bounds"], [-0.5, 1.5])

    def test_complete_case_effect_preserves_equal_class_weight(self):
        samples = deepcopy(self.samples[:3])
        samples[1]["gold"] = samples[0]["gold"]
        before, after = {}, {}
        for position, sample in enumerate(samples):
            for replicate in (1, 2):
                before[(sample["id"], replicate)] = {"valid": True, "brier": 1}
                after[(sample["id"], replicate)] = {
                    "valid": True,
                    "brier": 2 if position < 2 else 0,
                }
        effect = paired_effect(samples, before, after, 42, draws=80)
        self.assertEqual(effect["effects"]["brier"]["delta"], 0)

    def test_missing_method_keeps_accuracy_denominator_and_risk_uncertainty(self):
        records = [
            row
            for row in self.records
            if not (
                row["replicate"] == 2
                and row["method"] == "probability_feedback"
                and row["sample_id"] == self.samples[0]["id"]
            )
        ]
        result = analyze(self.samples, records, 42, bootstrap_draws=80)
        task = result["tasks"]["anli_nli"]
        self.assertEqual(task["scores"]["probability_feedback"]["accuracy"], 5 / 6)
        self.assertEqual(
            task["scores"]["probability_feedback"]["high_confidence_error_rate_bounds"], [0, 1 / 6]
        )
        self.assertEqual(task["primary"]["complete_source_groups"], 2)
        self.assertIsNone(task["primary"]["effects"]["brier"]["delta"])

    def test_average_tie_follows_options_order_not_peer_dict_order(self):
        sample = self.samples[0]
        label_order = list(sample["options"])
        records = deepcopy(self.records)
        for row in records:
            if row["sample_id"] == sample["id"] and row["model"] in MODELS[:2]:
                row["probabilities"] = {label: 1 / 3 for label in reversed(label_order)}
                row["choice"] = label_order[-1]
        result = analyze(self.samples, records, 42, bootstrap_draws=80)
        self.assertEqual(result["tasks"]["anli_nli"]["scores"]["peer_average"]["correct"], 6)

    def test_variability_is_full_pipeline_and_zero_events_use_sources(self):
        result = analyze(self.samples, self.records, 42, bootstrap_draws=80)
        variation = result["tasks"]["anli_nli"]["variability"]["probability_feedback"]
        self.assertEqual(variation["paired_source_groups"], 3)
        self.assertEqual(variation["choice_flip_rate"], 0)
        self.assertEqual(variation["mean_probability_l1"], 0)
        risk = result["tasks"]["anli_nli"]["source_any_high_confidence_error"]["peer_average"]
        self.assertEqual(risk["complete_sources"], 3)
        self.assertAlmostEqual(risk["zero_event_one_sided_95_upper"], 1 - 0.05 ** (1 / 3))


if __name__ == "__main__":
    unittest.main()
