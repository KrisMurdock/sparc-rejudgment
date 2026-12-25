import contextlib
import copy
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from sparc.client import canonical
from sparc.config import MODELS
from sparc.conll_study import openweight_analysis, openweight_fixed_peer
from sparc.conll_study.openweight_fixed_peer import (
    CANDIDATE_MODELS,
    PLAN_SHA256,
    V2_CANDIDATE_MODELS,
    V2_PLAN_SHA256,
    _model_provenance,
    _sha,
    _synthetic_preflight,
    build_plan,
    load_plan,
    main,
    probe,
    run_batch,
    select_pairs,
)
from sparc.openweight_runner import Journal, execute, load_prices, read_events


class FakeClient:
    def __init__(self):
        self.calls = []

    def complete(self, request):
        self.calls.append(request)
        return {
            "choice": "neutral",
            "probabilities": {"entailment": 0.1, "neutral": 0.8, "contradiction": 0.1},
            "response_model": request["model"],
            "usage": {"prompt_tokens": 20, "completion_tokens": 1},
            "response_sha256": "a" * 64,
        }


class SequenceClient(FakeClient):
    def __init__(self, failures):
        super().__init__()
        self.failures = failures

    def complete(self, request):
        index = len(self.calls)
        if index < len(self.failures) and self.failures[index] is not None:
            self.calls.append(request)
            error = RuntimeError("synthetic request failure")
            error.status_code = self.failures[index]
            raise error
        return super().complete(request)


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.requests = _synthetic_preflight()[:2]
        self.metadata = {"mode": "test", "plan_sha256": "a" * 64}

    def test_preflight_requests_are_bounded_synthetic_and_gold_free(self):
        requests = _synthetic_preflight()
        self.assertEqual(len(requests), 4)
        self.assertEqual({row["model"] for row in requests}, set(CANDIDATE_MODELS))
        self.assertEqual(
            {row["condition"] for row in requests}, {"baseline", "probability_feedback"}
        )
        for row in requests:
            self.assertEqual(row["request_sha256"], _sha(canonical(row["request"])))
            self.assertNotIn("gold", json.dumps(row["request"]))
            self.assertNotIn("GLUE", json.dumps(row["request"]))

    @patch("sparc.openweight_runner.time.sleep")
    def test_restart_does_not_repeat_completed_or_in_flight_call(self, _sleep):
        client = FakeClient()
        output = self.root / "run"
        execute(self.requests, output, self.metadata, client, max_calls=2, max_rps=2)
        execute(self.requests, output, self.metadata, client, max_calls=2, max_rps=2)
        self.assertEqual(len(client.calls), 2)
        started, finished = read_events(output / "journal.jsonl", self.requests)
        self.assertEqual(len(started), 2)
        self.assertEqual(len(finished), 2)

        interrupted = self.root / "interrupted"
        journal = Journal(interrupted, self.metadata, self.requests)
        journal.append(
            {
                "event": "start",
                "index": 0,
                "request_sha256": self.requests[0]["request_sha256"],
                "timestamp": "2026-12-03T00:00:00+00:00",
            }
        )
        other_client = FakeClient()
        summary = execute(
            self.requests, interrupted, self.metadata, other_client, max_calls=2, max_rps=2
        )
        self.assertEqual(summary["unknown"], 1)
        self.assertEqual(len(other_client.calls), 1)
        self.assertEqual(other_client.calls[0]["model"], self.requests[1]["model"])

    @patch("sparc.openweight_runner.time.sleep")
    def test_cost_breaker_stops_before_network_and_journal_binds_hash(self, _sleep):
        prices = {
            model: {
                "currency": "CNY",
                "input_per_million": 1_000_000,
                "output_per_million": 0,
            }
            for model in CANDIDATE_MODELS
        }
        client = FakeClient()
        output = self.root / "budget"
        summary = execute(
            self.requests,
            output,
            self.metadata,
            client,
            max_calls=2,
            max_rps=2,
            prices=prices,
            max_cost_cny=1,
        )
        self.assertEqual(summary["stopped_reason"], "cost_ceiling")
        self.assertEqual(summary["attempted"], 0)
        self.assertEqual(client.calls, [])
        with self.assertRaisesRegex(ValueError, "metadata differs"):
            Journal(output, {**self.metadata, "plan_sha256": "b" * 64}, self.requests)

        completed = self.root / "completed"
        execute(self.requests, completed, self.metadata, FakeClient(), max_calls=2, max_rps=2)
        tampered = copy.deepcopy(self.requests)
        tampered[0]["request_sha256"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "request hash differs"):
            read_events(completed / "journal.jsonl", tampered)

    def test_prices_reject_missing_model_and_negative_values(self):
        path = self.root / "prices.json"
        path.write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "exactly"):
            load_prices(path, CANDIDATE_MODELS)
        values = {
            model: {"currency": "CNY", "input_per_million": 1, "output_per_million": -1}
            for model in CANDIDATE_MODELS
        }
        path.write_text(json.dumps(values), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Invalid price"):
            load_prices(path, CANDIDATE_MODELS)

    @patch("sparc.openweight_runner.time.sleep")
    def test_isolated_transient_failure_is_missing_and_batch_continues(self, _sleep):
        requests = _synthetic_preflight()
        client = SequenceClient([500])
        summary = execute(
            requests,
            self.root / "transient",
            self.metadata,
            client,
            max_calls=4,
            max_rps=2,
            continue_on_failure=True,
            stop_on_permanent_error=True,
            max_consecutive_failures=5,
        )
        self.assertEqual(summary["attempted"], 4)
        self.assertEqual(summary["errors"], 1)
        self.assertEqual(summary["ok"], 3)
        self.assertIsNone(summary["stopped_reason"])

    @patch("sparc.openweight_runner.time.sleep")
    def test_permanent_error_stops_and_restart_cannot_bypass_breaker(self, _sleep):
        requests = _synthetic_preflight()
        output = self.root / "permanent"
        client = SequenceClient([400])
        options = dict(
            max_calls=4,
            max_rps=2,
            continue_on_failure=True,
            stop_on_permanent_error=True,
            max_consecutive_failures=5,
        )
        first = execute(requests, output, self.metadata, client, **options)
        second = execute(requests, output, self.metadata, client, **options)
        self.assertEqual(first["stopped_reason"], "permanent_http_400")
        self.assertEqual(second["stopped_reason"], "permanent_http_400")
        self.assertEqual(len(client.calls), 1)

    @patch("sparc.openweight_runner.time.sleep")
    def test_five_consecutive_transient_failures_stop_and_restart_stays_stopped(self, _sleep):
        requests = _synthetic_preflight() * 2
        output = self.root / "streak"
        client = SequenceClient([429, 500, 429, 500, 429])
        options = dict(
            max_calls=8,
            max_rps=2,
            continue_on_failure=True,
            stop_on_permanent_error=True,
            max_consecutive_failures=5,
        )
        first = execute(requests, output, self.metadata, client, **options)
        second = execute(requests, output, self.metadata, client, **options)
        self.assertEqual(first["stopped_reason"], "consecutive_failures")
        self.assertEqual(second["stopped_reason"], "consecutive_failures")
        self.assertEqual(len(client.calls), 5)

    @patch("sparc.conll_study.openweight_fixed_peer._client")
    @patch("sparc.openweight_runner.time.sleep")
    def test_probe_uses_only_synthetic_text_for_supplied_candidates(self, _sleep, mock_client):
        candidate_models = ("qwen3.5-35b-a3b", "volcengine/deepseek-v3.2")
        client = FakeClient()
        mock_client.return_value = client
        report = probe(candidate_models, self.root / "probe", self.root / "unused", 1)
        self.assertTrue(report["contract_pass"])
        self.assertEqual(len(client.calls), 4)
        self.assertEqual({row["model"] for row in client.calls}, set(candidate_models))
        self.assertTrue((self.root / "probe" / "probe-summary.json").exists())
        for request in client.calls:
            self.assertNotIn("GLUE", json.dumps(request))

    @patch("sparc.conll_study.openweight_fixed_peer._client")
    @patch("sparc.openweight_runner.time.sleep")
    def test_probe_rejects_response_model_routed_to_another_family(self, _sleep, mock_client):
        class MismatchedClient(FakeClient):
            def complete(self, request):
                result = super().complete(request)
                result["response_model"] = "deepseek-v4-flash"
                return result

        mock_client.return_value = MismatchedClient()
        report = probe(("deepseek-v3.2",), self.root / "mismatch", self.root / "unused", 1)
        self.assertFalse(report["contract_pass"])
        self.assertEqual(report["ok"], 2)
        self.assertTrue(
            all(not check["response_model_matches_request"] for check in report["checks"])
        )

    @patch("sparc.conll_study.openweight_fixed_peer._client")
    @patch("sparc.openweight_runner.time.sleep")
    def test_probe_freezes_non_thinking_request_parameter(self, _sleep, mock_client):
        client = FakeClient()
        mock_client.return_value = client
        report = probe(("qwen3.8-27b",), self.root / "nonthinking", self.root / "unused", 1, True)
        self.assertTrue(report["contract_pass"])
        self.assertTrue(
            all(
                request["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
                for request in client.calls
            )
        )

    def test_failed_or_falsely_marked_preflight_cannot_start_batch(self):
        preflight_dir = self.root / "preflight"
        synthetic = _synthetic_preflight()
        metadata = {
            "plan_sha256": PLAN_SHA256,
            "synthetic_request_sha256": _sha(b"".join(canonical(row) + b"\n" for row in synthetic)),
        }
        journal = Journal(preflight_dir, metadata, synthetic)
        journal.append(
            {
                "event": "start",
                "index": 0,
                "request_sha256": synthetic[0]["request_sha256"],
            }
        )
        journal.append(
            {
                "event": "finish",
                "index": 0,
                "request_sha256": synthetic[0]["request_sha256"],
                "status": "error",
                "error_code": "BadRequestError",
            }
        )
        (preflight_dir / "preflight-summary.json").write_bytes(
            canonical({"contract_pass": True, "plan_sha256": PLAN_SHA256}) + b"\n"
        )
        arguments = SimpleNamespace(
            plan_dir=self.root / "plan",
            preflight_dir=preflight_dir,
            approved_plan_sha256=PLAN_SHA256,
        )
        with (
            patch(
                "sparc.conll_study.openweight_fixed_peer.load_plan",
                return_value=(
                    {"plan_sha256": PLAN_SHA256, "candidate_models": list(CANDIDATE_MODELS)},
                    [],
                ),
            ),
            patch("sparc.conll_study.openweight_fixed_peer._client") as client,
            self.assertRaisesRegex(ValueError, "must pass the frozen preflight"),
        ):
            run_batch(arguments)
        client.assert_not_called()

    def test_unfrozen_candidate_plan_cannot_start_batch(self):
        arguments = SimpleNamespace(
            plan_dir=self.root / "draft-plan",
            approved_plan_sha256="b" * 64,
        )
        with (
            patch(
                "sparc.conll_study.openweight_fixed_peer.load_plan",
                return_value=(
                    {
                        "plan_sha256": "b" * 64,
                        "candidate_models": ["candidate-a", "candidate-b"],
                    },
                    [],
                ),
            ),
            patch("sparc.conll_study.openweight_fixed_peer._client") as client,
            self.assertRaisesRegex(ValueError, "committed frozen model and request plan"),
        ):
            run_batch(arguments)
        client.assert_not_called()

    @patch("sparc.openweight_runner.time.sleep")
    def test_passing_preflight_and_explicit_budget_run_bounded_batch(self, _sleep):
        synthetic = _synthetic_preflight()
        preflight_dir = self.root / "passing-preflight"
        metadata = {
            "plan_sha256": PLAN_SHA256,
            "synthetic_request_sha256": _sha(b"".join(canonical(row) + b"\n" for row in synthetic)),
        }
        preflight = execute(
            synthetic,
            preflight_dir,
            metadata,
            FakeClient(),
            max_calls=4,
            max_rps=2,
        )
        self.assertEqual(preflight["ok"], 4)
        (preflight_dir / "preflight-summary.json").write_bytes(
            canonical({"contract_pass": True, "plan_sha256": PLAN_SHA256}) + b"\n"
        )
        prices = {
            model: {"currency": "CNY", "input_per_million": 0.1, "output_per_million": 1}
            for model in CANDIDATE_MODELS
        }
        prices_file = self.root / "prices.json"
        prices_file.write_bytes(canonical(prices))
        revisions_file = self.root / "revisions.json"
        revisions_file.write_bytes(
            canonical(
                {
                    model: {
                        "verification": "verified",
                        "upstream_repo": "Qwen/example",
                        "revision": "a" * 40,
                        "provider_confirmation": "test fixture",
                    }
                    for model in CANDIDATE_MODELS
                }
            )
        )
        arguments = SimpleNamespace(
            plan_dir=self.root / "plan",
            preflight_dir=preflight_dir,
            approved_plan_sha256=PLAN_SHA256,
            revision_mapping_file=revisions_file,
            allow_unverified_revisions=False,
            prices_file=prices_file,
            output_dir=self.root / "approved-run",
            env_file=self.root / "unused-env",
            max_calls=2,
            max_cost_cny=1,
            usd_cny=7.2,
            max_rps=2,
        )
        client = FakeClient()
        with (
            patch(
                "sparc.conll_study.openweight_fixed_peer.load_plan",
                return_value=(
                    {"plan_sha256": PLAN_SHA256, "candidate_models": list(CANDIDATE_MODELS)},
                    self.requests,
                ),
            ),
            patch("sparc.conll_study.openweight_fixed_peer._client", return_value=client),
        ):
            summary = run_batch(arguments)
        self.assertEqual(summary["ok"], 2)
        self.assertEqual(len(client.calls), 2)
        saved = json.loads((arguments.output_dir / "metadata.json").read_bytes())
        self.assertEqual(saved["weight_revisions"], {model: "a" * 40 for model in CANDIDATE_MODELS})
        self.assertTrue(
            all(entry["verification"] == "verified" for entry in saved["model_provenance"].values())
        )
        self.assertEqual(saved["prices"], prices)
        self.assertTrue(saved["stop_on_permanent_error"])
        self.assertEqual(saved["max_consecutive_failures"], 5)

    @patch("sparc.openweight_runner.time.sleep")
    def test_unverified_provenance_needs_explicit_switch_and_records_observed_identity(
        self, _sleep
    ):
        class IdentifiedClient(FakeClient):
            def complete(self, request):
                result = super().complete(request)
                result["response_model"] = request["model"].split("/")[-1]
                result["system_fingerprint"] = "fingerprint-" + result["response_model"]
                return result

        synthetic = _synthetic_preflight(V2_CANDIDATE_MODELS, V2_CANDIDATE_MODELS)
        preflight_dir = self.root / "v2-preflight"
        metadata = {
            "plan_sha256": V2_PLAN_SHA256,
            "synthetic_request_sha256": _sha(b"".join(canonical(row) + b"\n" for row in synthetic)),
        }
        execute(synthetic, preflight_dir, metadata, IdentifiedClient(), max_calls=4, max_rps=2)
        (preflight_dir / "preflight-summary.json").write_bytes(
            canonical({"contract_pass": True, "plan_sha256": V2_PLAN_SHA256}) + b"\n"
        )
        mapping = {model: {"verification": "unverified"} for model in V2_CANDIDATE_MODELS}
        revisions_file = self.root / "unverified.json"
        revisions_file.write_bytes(canonical(mapping))
        prices_file = self.root / "v2-prices.json"
        prices_file.write_bytes(
            canonical(
                {
                    model: {"currency": "CNY", "input_per_million": 0.1, "output_per_million": 1}
                    for model in V2_CANDIDATE_MODELS
                }
            )
        )
        arguments = SimpleNamespace(
            plan_dir=self.root / "v2-plan",
            preflight_dir=preflight_dir,
            approved_plan_sha256=V2_PLAN_SHA256,
            revision_mapping_file=revisions_file,
            allow_unverified_revisions=False,
            prices_file=prices_file,
            output_dir=self.root / "v2-run",
            env_file=self.root / "unused-env",
            max_calls=2,
            max_cost_cny=1,
            usd_cny=7.2,
            max_rps=2,
        )
        plan = synthetic[:2]
        client = IdentifiedClient()
        with (
            patch(
                "sparc.conll_study.openweight_fixed_peer.load_plan",
                return_value=(
                    {
                        "plan_sha256": V2_PLAN_SHA256,
                        "candidate_models": list(V2_CANDIDATE_MODELS),
                        "disable_thinking_models": list(V2_CANDIDATE_MODELS),
                    },
                    plan,
                ),
            ),
            patch("sparc.conll_study.openweight_fixed_peer._client", return_value=client),
        ):
            with self.assertRaisesRegex(ValueError, "explicit approval"):
                run_batch(arguments)
            self.assertEqual(client.calls, [])
            arguments.allow_unverified_revisions = True
            summary = run_batch(arguments)
        self.assertEqual(summary["ok"], 2)
        saved = json.loads((arguments.output_dir / "metadata.json").read_bytes())
        self.assertEqual(saved["weight_revisions"], {model: None for model in V2_CANDIDATE_MODELS})
        self.assertEqual(
            {model: entry["verification"] for model, entry in saved["model_provenance"].items()},
            {model: "unverified" for model in V2_CANDIDATE_MODELS},
        )
        self.assertTrue(all(saved["expected_fingerprints"].values()))

        _, finished = read_events(preflight_dir / "journal.jsonl", synthetic)
        mapping[V2_CANDIDATE_MODELS[0]]["revision"] = "a" * 40
        with self.assertRaisesRegex(ValueError, "cannot claim a revision"):
            _model_provenance(mapping, V2_CANDIDATE_MODELS, synthetic, finished, True)

    @patch("sparc.openweight_runner.time.sleep")
    def test_fingerprint_drift_stops_batch_and_restart(self, _sleep):
        requests = _synthetic_preflight()

        class DriftClient(FakeClient):
            def complete(self, request):
                result = super().complete(request)
                result["system_fingerprint"] = "new-backend"
                return result

        client = DriftClient()
        output = self.root / "drift"
        options = dict(
            max_calls=4,
            max_rps=2,
            continue_on_failure=True,
            stop_on_permanent_error=True,
            max_consecutive_failures=5,
            expected_fingerprints={model: "original-backend" for model in CANDIDATE_MODELS},
        )
        first = execute(requests, output, self.metadata, client, **options)
        second = execute(requests, output, self.metadata, client, **options)
        self.assertEqual(first["stopped_reason"], "permanent_contract_system_fingerprint_mismatch")
        self.assertEqual(second["stopped_reason"], first["stopped_reason"])
        self.assertEqual(len(client.calls), 1)

    def test_preflight_cli_exits_nonzero_on_failed_contract(self):
        command = [
            "openweight_fixed_peer",
            "preflight",
            "--plan-dir",
            "plan",
            "--output-dir",
            "out",
            "--env-file",
            ".env",
        ]
        with (
            patch.object(sys, "argv", command),
            patch(
                "sparc.conll_study.openweight_fixed_peer.preflight",
                return_value={"contract_pass": False},
            ),
            contextlib.redirect_stdout(io.StringIO()),
            self.assertRaises(SystemExit) as stopped,
        ):
            main()
        self.assertEqual(stopped.exception.code, 2)


def synthetic_study():
    samples, old_records = [], []
    patterns = (
        ("contradiction", "contradiction"),
        ("entailment", "entailment"),
        ("entailment", "neutral"),
        ("neutral", "neutral"),
    )
    probabilities = {"entailment": 0.1, "neutral": 0.8, "contradiction": 0.1}
    for pattern_index, pattern in enumerate(patterns):
        for pair_index in range(30):
            group_id = f"pair:{pattern_index}:{pair_index}"
            for direction, gold in enumerate(pattern):
                sample_id = f"{group_id}:{direction}"
                samples.append(
                    {
                        "id": sample_id,
                        "group_id": group_id,
                        "gold": gold,
                        "options": {name: name for name in probabilities},
                        "state": {"premise": "A sentence.", "hypothesis": "Another sentence."},
                    }
                )
                for model in MODELS:
                    old_records.append(
                        {
                            "sample_id": sample_id,
                            "model": model,
                            "method": "baseline",
                            "replicate": 1,
                            "status": "ok",
                            "choice": "neutral",
                            "probabilities": probabilities,
                            "request_sha256": "a" * 64,
                        }
                    )
    _, raw = build_plan(samples, old_records, expected_hash=None)
    return samples, old_records, [json.loads(line) for line in raw.splitlines()]


class AnalysisTests(unittest.TestCase):
    def test_new_candidate_pair_produces_separate_hashed_plan(self):
        samples, old_records, _ = synthetic_study()
        models = ("qwen3.5-35b-a3b", "volcengine/deepseek-v3.2")
        manifest, raw = build_plan(
            samples,
            old_records,
            expected_hash=None,
            candidate_models=models,
            disable_thinking_models=(models[0],),
        )
        self.assertEqual(manifest["candidate_models"], list(models))
        self.assertEqual(manifest["disable_thinking_models"], [models[0]])
        self.assertNotEqual(manifest["plan_sha256"], PLAN_SHA256)
        with tempfile.TemporaryDirectory() as folder:
            plan_dir = Path(folder)
            (plan_dir / "manifest.json").write_bytes(canonical(manifest) + b"\n")
            (plan_dir / "plan.jsonl").write_bytes(raw)
            with patch.object(
                openweight_fixed_peer, "SELECTION_SHA256", manifest["selection_sha256"]
            ):
                loaded, rows = load_plan(plan_dir)
            self.assertEqual(loaded["plan_sha256"], manifest["plan_sha256"])
            self.assertEqual(len(rows), 2880)
            self.assertEqual({row["model"] for row in rows}, set(models))
            self.assertTrue(
                all(
                    row["request"].get("extra_body")
                    == (
                        {"chat_template_kwargs": {"enable_thinking": False}}
                        if row["model"] == models[0]
                        else None
                    )
                    for row in rows
                )
            )

    def test_full_and_missing_pair_coverage_use_same_frozen_units(self):
        samples, old_records, plan = synthetic_study()
        result = {
            "choice": "neutral",
            "probabilities": {"entailment": 0.1, "neutral": 0.8, "contradiction": 0.1},
        }
        finished = {
            index: {
                "status": "ok",
                "request_sha256": row["request_sha256"],
                "result": result,
            }
            for index, row in enumerate(plan)
        }

        def unlocked_selection(samples, old):
            return select_pairs(samples, old, expected_hash=None)

        with patch.object(openweight_analysis, "select_pairs", side_effect=unlocked_selection):
            report = openweight_analysis.analyze(samples, old_records, plan, finished, draws=0)
            self.assertEqual(report["inference_status"], "full_coverage_exploratory")
            primary = report["reviewers"][CANDIDATE_MODELS[0]]["peer_sets"]["AD"][
                "probability_minus_pool"
            ]
            self.assertEqual(primary["complete_pairs"], 120)
            self.assertAlmostEqual(primary["brier_delta_complete_pairs"], 0)
            missing_index = next(
                index
                for index, row in enumerate(plan)
                if row["model"] == CANDIDATE_MODELS[0]
                and row["peer_set"] == "AD"
                and row["condition"] == "probability_feedback"
            )
            del finished[missing_index]
            partial = openweight_analysis.analyze(samples, old_records, plan, finished, draws=0)
            self.assertEqual(partial["inference_status"], "incomplete_exploratory")
            primary = partial["reviewers"][CANDIDATE_MODELS[0]]["peer_sets"]["AD"][
                "probability_minus_pool"
            ]
            self.assertEqual(primary["complete_pairs"], 119)
            self.assertLess(primary["all_planned_brier_missing_bounds"][0], 0)
            self.assertGreater(primary["all_planned_brier_missing_bounds"][1], 0)
