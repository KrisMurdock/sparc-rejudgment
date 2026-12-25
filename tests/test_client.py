import contextlib
import io
import json
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from sparc.client import Budget, Client, DecisionError, decode
from sparc.config import MODELS, Config
from sparc.logger import Logger


def response(probabilities=None):
    return json.dumps(
        {
            "answers": {
                "result": {
                    "type": "choice",
                    "choice": "yes",
                    "probabilities": probabilities or {"yes": 0.8, "no": 0.2},
                    "confidence": 0.8,
                }
            },
            "usage": {"input_tokens": 10},
            "model": "test-version",
        }
    ).encode()


class ContractTests(unittest.TestCase):
    def test_decode_preserves_probabilities_and_version(self):
        result = decode(response(), {"yes": "yes", "no": "no"})
        self.assertEqual(result.probabilities, {"yes": 0.8, "no": 0.2})
        self.assertEqual(result.response_model, "test-version")

    def test_invalid_probabilities_fail(self):
        for probabilities in [
            {"yes": 0.8},
            {"yes": 1.2, "no": -0.2},
            {"yes": 0.4, "no": 0.4},
            {"yes": True, "no": 0},
        ]:
            with self.subTest(probabilities=probabilities), self.assertRaises(DecisionError):
                decode(response(probabilities), {"yes": "yes", "no": "no"})

    def test_no_text_probability_fallback(self):
        with self.assertRaises(DecisionError):
            decode(b'{"choices":[{"message":{"content":"yes, 0.8"}}]}', {"yes": "yes"})

    def test_missing_configuration_and_nonlocal_http_fail(self):
        for values in [
            {},
            {"SPARC_BASE_URL": "https://example.com"},
            {"SPARC_BASE_URL": "http://example.com", "SPARC_API_KEY": "test"},
        ]:
            with self.subTest(values=values), self.assertRaises(ValueError):
                Config.load(values)

    def test_call_and_cost_caps(self):
        budget = Budget(Config("https://example.com", "test", max_calls=1))
        budget.reserve(MODELS[0], 100)
        with self.assertRaises(DecisionError):
            budget.reserve(MODELS[0], 100)
        budget = Budget(Config("https://example.com", "test", max_cost_cny=0.000001))
        with self.assertRaises(DecisionError):
            budget.reserve(MODELS[0], 100)


class HTTPTests(unittest.TestCase):
    def setUp(self):
        self.requests = []
        self.statuses = [200]
        self.delay = 0
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                parent.requests.append((self.path, self.headers.get("Authorization")))
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                time.sleep(parent.delay)
                status = parent.statuses.pop(0) if parent.statuses else 200
                self.send_response(status)
                if status == 302:
                    self.send_header("Location", "/redirect-capture")
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                try:
                    self.wfile.write(response())
                except BrokenPipeError:
                    pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever)
        self.thread.start()
        self.temporary = tempfile.TemporaryDirectory()
        self.config = Config(
            f"http://127.0.0.1:{self.server.server_port}/v1", "test-secret", max_rps=20
        )
        self.logger = Logger(Path(self.temporary.name), {}, ("test-secret",))
        self.client = Client(self.config, self.logger)
        self.payload = {
            "model": MODELS[0],
            "state": {"sample": "public"},
            "questions": {
                "result": {
                    "type": "choice",
                    "instructions": "Choose",
                    "criteria": {"yes": "yes", "no": "no"},
                },
            },
        }

    def tearDown(self):
        self.client.cancelled.set()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.temporary.cleanup()

    def test_native_path_and_authorization(self):
        result, metadata = self.client.decide(self.payload)
        self.assertEqual(result.choice, "yes")
        self.assertEqual(metadata["attempts"], 1)
        self.assertEqual(self.requests, [("/v1/decisions", "Bearer test-secret")])

    def test_auth_failure_is_not_retried(self):
        for status in [401, 403]:
            self.statuses = [status]
            with self.assertRaises(DecisionError) as captured:
                self.client.decide(self.payload)
            self.assertEqual(captured.exception.status, status)
        self.assertEqual(len(self.requests), 2)

    def test_transient_failure_is_retried(self):
        self.statuses = [503, 200]
        with contextlib.redirect_stdout(io.StringIO()):
            _, metadata = self.client.decide(self.payload)
        self.assertEqual(metadata["attempts"], 2)

    def test_redirect_is_rejected_without_forwarding_credentials(self):
        self.statuses = [302]
        with self.assertRaises(DecisionError) as captured:
            self.client.decide(self.payload)
        self.assertEqual(captured.exception.status, 302)
        self.assertEqual(len(self.requests), 1)

    def test_timeout_is_bounded_and_cancellation_stops_calls(self):
        self.delay = 0.1
        config = Config(self.config.base_url, "test-secret", timeout=0.02, max_attempts=1)
        client = Client(config, self.logger)
        with self.assertRaises(DecisionError):
            client.decide(self.payload)
        client.cancelled.set()
        with self.assertRaises(DecisionError) as captured:
            client.decide(self.payload)
        self.assertEqual(captured.exception.kind, "cancelled")

    def test_logger_redacts_secrets_and_file_has_no_colors(self):
        logger = Logger(
            Path(self.temporary.name),
            {"LOG_COLOR": "always", "LOG_MAX_BYTES": "100"},
            ("test-secret",),
        )
        with contextlib.redirect_stdout(io.StringIO()):
            logger.info("Public operation test-secret", authorization="test-secret")
            logger.info("Another operation", account="public")
        files = list(Path(self.temporary.name).glob("*"))
        self.assertTrue(any(path.suffix == ".gz" for path in files))
        text = logger.path.read_text()
        self.assertNotIn("test-secret", text)
        self.assertNotIn("\x1b", text)
        self.assertIn("[INFO]", text)


if __name__ == "__main__":
    unittest.main()
