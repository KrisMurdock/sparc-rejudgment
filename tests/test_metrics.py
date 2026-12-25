import unittest

from sparc.metrics import paired, score


class MetricTests(unittest.TestCase):
    def setUp(self):
        self.samples = [
            {
                "id": "one",
                "group_id": "source",
                "gold": "yes",
                "options": {"yes": "yes", "no": "no"},
            },
            {
                "id": "two",
                "group_id": "source",
                "gold": "no",
                "options": {"yes": "yes", "no": "no"},
            },
        ]
        self.baseline = [
            {
                "sample_id": "one",
                "status": "ok",
                "choice": "no",
                "probabilities": {"yes": 0.2, "no": 0.8},
            },
            {
                "sample_id": "two",
                "status": "ok",
                "choice": "no",
                "probabilities": {"yes": 0.2, "no": 0.8},
            },
        ]

    def test_scores_have_known_values(self):
        result = score(self.samples, self.baseline)
        self.assertEqual(result["accuracy"], 0.5)
        self.assertAlmostEqual(result["brier"], 0.68)
        self.assertAlmostEqual(result["ece_10"], 0.3)

    def test_missing_responses_are_errors_not_removed_from_accuracy(self):
        result = score(self.samples, [self.baseline[1]])
        self.assertEqual(result["accuracy"], 0.5)
        self.assertEqual(result["valid"], 1)

    def test_clustered_corrections_and_regressions(self):
        reviewed = [dict(self.baseline[0], choice="yes"), self.baseline[1]]
        result = paired(self.samples, self.baseline, reviewed, 42)
        self.assertEqual(result["corrected"], 1)
        self.assertEqual(result["harmed"], 0)
        self.assertEqual(result["independent_groups"], 1)
        self.assertEqual(result["accuracy_delta"], 0.5)
        self.assertEqual(result["cluster_bootstrap_95"], [0.5, 0.5])

    def test_failed_response_is_not_a_semantic_regression(self):
        reviewed = [dict(self.baseline[0], choice="yes"), {"sample_id": "two", "status": "error"}]
        result = paired(self.samples, self.baseline, reviewed, 42)
        self.assertEqual(result["harmed"], 0)
        self.assertEqual(result["both_valid"], 1)


if __name__ == "__main__":
    unittest.main()
