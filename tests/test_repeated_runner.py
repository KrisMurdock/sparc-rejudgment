import contextlib
import hashlib
import io
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from test_repeated_metrics import fixtures

from sparc.cli import main, parser
from sparc.client import Budget, Client, Decision, DecisionError, canonical
from sparc.config import Config
from sparc.logger import Logger
from sparc.repeated import RepeatedExperiment, replay


class RepeatedMockClient:
    def __init__(self, config, fail_once=False, auth=None):
        self.budget = Budget(config)
        self.cancelled = threading.Event()
        self.requests = []
        self.lock = threading.Lock()
        self.fail_once, self.auth = fail_once, auth

    def decide(self, request):
        if self.cancelled.is_set():
            raise DecisionError("cancelled")
        self.budget.reserve(request["model"], len(canonical(request)))
        with self.lock:
            self.requests.append(request)
            if self.auth:
                raise DecisionError("http_error", self.auth)
            if self.fail_once:
                self.fail_once = False
                raise DecisionError("invalid_response_contract")
        labels = list(request["questions"]["result"]["criteria"])
        probabilities = {label: 0.2 / (len(labels) - 1) for label in labels}
        probabilities[labels[0]] = 0.8
        return Decision(
            labels[0],
            probabilities,
            0.8,
            {"input_tokens": 10},
            "mock-version",
            "mock-id",
            "mock-response-hash",
        ), {"attempts": 1, "latency_seconds": 0.01, "payload_bytes": len(canonical(request))}


class RepeatedRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.samples, _ = fixtures()
        self.data = self.root / "data"
        self.data.mkdir()
        raw = b"".join(canonical(row) + b"\n" for row in self.samples)
        self.manifest = {
            "schema_version": 1,
            "purpose": "repeated_pipeline_confirmation",
            "seed": 42,
            "samples": 9,
            "independent_groups": 9,
            "task_counts": {"anli_nli": 3, "trec_coarse": 6},
            "subset_sha256": hashlib.sha256(raw).hexdigest(),
            "sources": [],
        }
        (self.data / "pilot.jsonl").write_bytes(raw)
        (self.data / "manifest.json").write_bytes(canonical(self.manifest))
        self.config = Config(
            "https://example.com/llmproxy/v1",
            "secret-test-value",
            workers=2,
            max_calls=200,
            max_cost_cny=1,
        )
        self.logger = Logger(self.root / "logs", {}, (self.config.api_key,))

    def tearDown(self):
        self.temporary.cleanup()

    def run_experiment(self, client=None, name="run"):
        client = client or RepeatedMockClient(self.config)
        with contextlib.redirect_stdout(io.StringIO()):
            metadata = RepeatedExperiment(
                self.config,
                self.logger,
                self.root / name,
                self.root / "cache",
                client=client,
                bootstrap_draws=80,
            ).run(self.samples, self.manifest, 42)
        return metadata, client

    def test_real_repeated_calls_use_same_initial_bytes_but_separate_namespaces(self):
        metadata, client = self.run_experiment()
        self.assertEqual(metadata["records"], 108)
        self.assertEqual(metadata["network_attempts"], 108)
        self.assertEqual(metadata["cache_hits"], 0)
        self.assertEqual(len(client.requests), 108)
        rows = list(map(json.loads, (self.root / "run/requests.jsonl").read_bytes().splitlines()))
        self.assertEqual(
            len(
                {(row["sample_id"], row["replicate"], row["model"], row["method"]) for row in rows}
            ),
            108,
        )
        self.assertEqual({row["cache_namespace"] for row in rows}, {"replicate-1", "replicate-2"})
        for row in rows:
            self.assertNotIn("replicate", row["request"]["state"])
            self.assertNotIn("nonce", row["request"]["state"])
        baseline = [row for row in rows if row["method"] == "baseline"]
        self.assertEqual(len({row["request_sha256"] for row in baseline}), 27)
        for request_hash in {row["request_sha256"] for row in baseline}:
            self.assertEqual(sum(row["request_sha256"] == request_hash for row in baseline), 2)

    def test_nonempty_cache_rejected_instead_of_fake_repeat(self):
        self.run_experiment()
        with self.assertRaises(ValueError):
            RepeatedExperiment(self.config, self.logger, self.root / "second", self.root / "cache")

    def test_strict_offline_replay_matches_metrics_and_makes_no_client(self):
        self.run_experiment()
        with (
            patch(
                "sparc.repeated.Client", side_effect=AssertionError("network client forbidden")
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            metadata = replay(self.data, self.root / "run", self.root / "replay", self.logger)
        self.assertEqual(metadata["network_attempts"], 0)
        self.assertEqual(metadata["cache_hits"], 108)
        self.assertEqual(
            (self.root / "run/metrics.json").read_bytes(),
            (self.root / "replay/metrics.json").read_bytes(),
        )

    def test_missing_or_corrupt_cache_refuses_replay(self):
        self.run_experiment()
        cache = next((self.root / "cache/replicate-1").glob("*.json"))
        cache.write_bytes(b"{}")
        with self.assertRaises(ValueError):
            replay(self.data, self.root / "run", self.root / "replay", self.logger)
        self.assertFalse((self.root / "replay").exists())

    def test_record_tampering_rejected(self):
        self.run_experiment()
        path = self.root / "run/requests.jsonl"
        path.write_bytes(path.read_bytes() + b"\n")
        with self.assertRaises(ValueError):
            replay(self.data, self.root / "run", self.root / "replay", self.logger)

    def test_original_contract_failure_and_derived_missing_reviews_survive_replay(self):
        metadata, client = self.run_experiment(RepeatedMockClient(self.config, fail_once=True))
        self.assertGreater(metadata["failures"], 1)
        self.assertLess(len(client.requests), 108)
        with contextlib.redirect_stdout(io.StringIO()):
            replayed = replay(self.data, self.root / "run", self.root / "replay", self.logger)
        self.assertEqual(replayed["network_attempts"], 0)
        self.assertEqual(replayed["failures"], metadata["failures"])
        self.assertEqual(
            (self.root / "run/metrics.json").read_bytes(),
            (self.root / "replay/metrics.json").read_bytes(),
        )

    def test_authentication_and_shared_budget_abort_preserve_interruption(self):
        for kind in (401, 403, "budget"):
            with self.subTest(kind=kind):
                name = "abort-" + str(kind)
                config = (
                    self.config
                    if kind != "budget"
                    else Config(self.config.base_url, self.config.api_key, max_calls=3)
                )
                client = RepeatedMockClient(config, auth=kind if isinstance(kind, int) else None)
                experiment = RepeatedExperiment(
                    config,
                    self.logger,
                    self.root / name,
                    self.root / (name + "-cache"),
                    client=client,
                    bootstrap_draws=80,
                )
                with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(DecisionError):
                    experiment.run(self.samples, self.manifest, 42)
                metadata = json.loads((self.root / name / "metadata.json").read_bytes())
                self.assertTrue(metadata["interrupted"])
                self.assertLessEqual(client.budget.calls, 3)
                self.assertTrue(client.cancelled.is_set())

    def test_invalid_native_response_evidence_is_bounded_and_redacted(self):
        client = Client(self.config, self.logger, capture_invalid_responses=True)
        response = MagicMock()
        body = (self.config.api_key + " " + "x" * 40000).encode()
        response.read.return_value = body
        response.__enter__.return_value = response
        client.opener.open = MagicMock(return_value=response)
        with self.assertRaises(DecisionError) as raised:
            client.decide(
                {
                    "model": "aliyun/decision-model",
                    "state": {},
                    "questions": {"result": {"criteria": {"yes": "yes"}}},
                }
            )
        evidence = raised.exception.evidence
        self.assertEqual(evidence["response_sha256"], hashlib.sha256(body).hexdigest())
        self.assertNotIn(self.config.api_key, evidence["body_text"])
        self.assertLessEqual(len(evidence["body_text"].encode()), 32768)
        self.assertTrue(evidence["truncated"])

    def test_cli_repeated_run_analyze_and_replay(self):
        env_file = self.root / "test.env"
        env_file.write_text(
            f"SPARC_BASE_URL={self.config.base_url}\nSPARC_API_KEY={self.config.api_key}\n"
        )
        env_file.chmod(0o600)
        client = RepeatedMockClient(self.config)
        common = ["--log-dir", str(self.root / "cli-logs")]
        run_args = common + [
            "--env-file",
            str(env_file),
            "run-repeated",
            "--data-dir",
            str(self.data),
            "--results-dir",
            str(self.root),
            "--cache-dir",
            str(self.root / "cli-cache"),
            "--run-name",
            "cli-run",
        ]
        with (
            patch("sparc.repeated.Client", return_value=client),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(main(run_args), 0)
        original = (self.root / "cli-run/metrics.json").read_bytes()
        with (
            patch("sparc.repeated.Client", side_effect=AssertionError("offline only")),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(
                main(
                    common
                    + [
                        "analyze-repeated",
                        "--data-dir",
                        str(self.data),
                        "--run-dir",
                        str(self.root / "cli-run"),
                    ]
                ),
                0,
            )
            self.assertEqual(
                main(
                    common
                    + [
                        "replay-repeated",
                        "--data-dir",
                        str(self.data),
                        "--run-dir",
                        str(self.root / "cli-run"),
                        "--output-dir",
                        str(self.root / "cli-replay"),
                    ]
                ),
                0,
            )
        self.assertEqual(original, (self.root / "cli-replay/metrics.json").read_bytes())

    def test_cli_missing_configuration_does_not_create_network_client(self):
        self.assertIn("run-repeated", parser().format_help())
        with (
            patch.dict("os.environ", {}, clear=True),
            patch("sparc.repeated.Client", side_effect=AssertionError("no configuration")),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(
                main(
                    [
                        "--log-dir",
                        str(self.root / "missing-logs"),
                        "run-repeated",
                        "--data-dir",
                        str(self.data),
                    ]
                ),
                1,
            )

    def test_cancellation_and_input_budget_are_shared(self):
        for kind in ("cancel", "cost"):
            config = (
                self.config
                if kind == "cancel"
                else Config(self.config.base_url, self.config.api_key, max_cost_cny=0.00001)
            )
            client = RepeatedMockClient(config)
            if kind == "cancel":
                original = client.decide

                def cancel_after_first(request):
                    result = original(request)
                    client.cancelled.set()
                    return result

                client.decide = cancel_after_first
            experiment = RepeatedExperiment(
                config,
                self.logger,
                self.root / kind,
                self.root / (kind + "-cache"),
                client=client,
                bootstrap_draws=80,
            )
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(DecisionError):
                experiment.run(self.samples, self.manifest, 42)
            metadata = json.loads((self.root / kind / "metadata.json").read_bytes())
            self.assertTrue(metadata["interrupted"])
            self.assertLessEqual(client.budget.reserved_cost_cny, config.max_cost_cny)

    def test_cli_refuses_limits_above_approved_protocol(self):
        env_file = self.root / "limit.env"
        env_file.write_text(
            f"SPARC_BASE_URL={self.config.base_url}\nSPARC_API_KEY={self.config.api_key}\nSPARC_MAX_RPS=2\n"
        )
        with (
            patch("sparc.repeated.Client", side_effect=AssertionError("budget breach")),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(
                main(
                    [
                        "--env-file",
                        str(env_file),
                        "--log-dir",
                        str(self.root / "limits-logs"),
                        "run-repeated",
                        "--data-dir",
                        str(self.data),
                    ]
                ),
                1,
            )

    def test_native_invalid_evidence_saved_with_private_permissions(self):
        client = Client(self.config, self.logger, capture_invalid_responses=True)
        client.throttle = MagicMock()
        first = [True]

        def response_for(request, timeout):
            value = json.loads(request.data)
            if first[0]:
                first[0] = False
                raw = (self.config.api_key + " invalid json").encode()
            else:
                labels = list(value["questions"]["result"]["criteria"])
                probabilities = {label: 0.2 / (len(labels) - 1) for label in labels}
                probabilities[labels[0]] = 0.8
                raw = canonical(
                    {
                        "answers": {
                            "result": {
                                "type": "choice",
                                "choice": labels[0],
                                "probabilities": probabilities,
                            }
                        },
                        "usage": {"input_tokens": 10},
                        "model": "mock-native",
                    }
                )
            response = MagicMock()
            response.read.return_value = raw
            response.headers = {"X-Request-ID": "mock-proxy-id"}
            response.__enter__.return_value = response
            return response

        client.opener.open = MagicMock(side_effect=response_for)
        self.run_experiment(client)
        evidence = list((self.root / "run/private-evidence").glob("*.json"))
        self.assertEqual(len(evidence), 1)
        self.assertEqual(evidence[0].stat().st_mode & 0o777, 0o600)
        self.assertEqual(evidence[0].parent.stat().st_mode & 0o777, 0o700)
        self.assertNotIn(self.config.api_key.encode(), evidence[0].read_bytes())

    def test_distinct_expert_probabilities_replay_with_original_feedback_seed(self):
        client = RepeatedMockClient(self.config)
        original = client.decide

        def distinct_experts(request):
            decision, metadata = original(request)
            if request["model"] == "azure/Decision-1.1":
                labels = list(decision.probabilities)
                decision.probabilities = {label: 0.3 / (len(labels) - 1) for label in labels}
                decision.probabilities[labels[0]] = 0.7
            return decision, metadata

        client.decide = distinct_experts
        metadata, _ = self.run_experiment(client)
        self.assertEqual(metadata["request_seeds"], {"baseline": 42, "feedback": 43})
        with contextlib.redirect_stdout(io.StringIO()):
            replay(self.data, self.root / "run", self.root / "replay", self.logger)
        self.assertEqual(
            (self.root / "run/metrics.json").read_bytes(),
            (self.root / "replay/metrics.json").read_bytes(),
        )
        metadata.pop("request_seeds")
        (self.root / "run/metadata.json").write_bytes(canonical(metadata) + b"\n")
        with contextlib.redirect_stdout(io.StringIO()):
            replay(self.data, self.root / "run", self.root / "legacy-replay", self.logger)
        self.assertEqual(
            (self.root / "run/metrics.json").read_bytes(),
            (self.root / "legacy-replay/metrics.json").read_bytes(),
        )

    def test_replay_archived_source_keeps_owner_and_records_analysis_provenance(self):
        metadata, _ = self.run_experiment()
        metadata.pop("request_seeds", None)
        (self.root / "run/metadata.json").write_bytes(canonical(metadata) + b"\n")
        with (
            patch(
                "sparc.repeated.provenance",
                return_value={
                    "source_sha256": "new-analysis-source",
                    "git_sha": "new-analysis-commit",
                    "git_dirty": False,
                },
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            replayed = replay(self.data, self.root / "run", self.root / "replay", self.logger)
        self.assertEqual(replayed["source_sha256"], metadata["source_sha256"])
        self.assertEqual(replayed["analysis_provenance"]["source_sha256"], "new-analysis-source")


if __name__ == "__main__":
    unittest.main()
