import hashlib
import json
import math
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

from .config import INPUT_PRICES, Config
from .logger import Logger


def canonical(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


class DecisionError(Exception):
    def __init__(self, kind: str, status: int | None = None):
        super().__init__(kind)
        self.kind = kind
        self.status = status
        self.evidence = None
        self.metadata = {}


class RejectRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, new_url):
        raise urllib.error.HTTPError(request.full_url, code, "Redirect refused", headers, response)


@dataclass
class Decision:
    choice: str
    probabilities: dict[str, float]
    confidence: float | None
    usage: dict
    response_model: str | None
    request_id: str | None
    response_sha256: str


def decode(raw: bytes, options: dict[str, str]) -> Decision:
    try:
        value = json.loads(raw)
        answer = value["answers"]["result"]
        if answer["type"] != "choice" or answer["choice"] not in options:
            raise ValueError
        probabilities = answer["probabilities"]
        if set(probabilities) != set(options):
            raise ValueError
        for probability in probabilities.values():
            if isinstance(probability, bool) or not isinstance(probability, (int, float)):
                raise ValueError
            if not math.isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError
        if abs(sum(probabilities.values()) - 1) > 0.01:
            raise ValueError
        confidence = answer.get("confidence")
        if confidence is not None and (
            isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not math.isfinite(confidence)
            or not 0 <= confidence <= 1
        ):
            raise ValueError
        usage = value.get("usage", {})
        if not isinstance(usage, dict):
            raise ValueError
        usage = {
            name: count
            for name, count in usage.items()
            if name in {"input_tokens", "prompt_tokens", "output_tokens", "completion_tokens"}
            and isinstance(count, int)
            and not isinstance(count, bool)
            and count >= 0
        }
        response_model = value.get("model")
        if response_model is not None and not isinstance(response_model, str):
            raise ValueError
        return Decision(
            answer["choice"],
            probabilities,
            confidence,
            usage,
            response_model,
            None,
            hashlib.sha256(raw).hexdigest(),
        )
    except (ValueError, TypeError, KeyError, AttributeError) as error:
        raise DecisionError("invalid_response_contract") from error


class Budget:
    def __init__(self, config: Config):
        self.config = config
        self.calls = 0
        self.reserved_cost_cny = 0.0
        self.lock = threading.Lock()

    def reserve(self, model: str, payload_bytes: int) -> float:
        price, currency = INPUT_PRICES[model]
        exchange = self.config.usd_cny if currency == "USD" else 1
        reservation = payload_bytes * price * exchange / 1_000_000
        with self.lock:
            if self.calls >= self.config.max_calls:
                raise DecisionError("call_budget_exhausted")
            if self.reserved_cost_cny + reservation > self.config.max_cost_cny:
                raise DecisionError("estimated_input_cost_budget_exhausted")
            self.calls += 1
            self.reserved_cost_cny += reservation
        return reservation


class Client:
    def __init__(self, config: Config, logger: Logger, capture_invalid_responses=False):
        self.config = config
        self.logger = logger
        self.budget = Budget(config)
        self.cancelled = threading.Event()
        self.rate_lock = threading.Lock()
        self.next_start = 0.0
        self.opener = urllib.request.build_opener(RejectRedirect())
        self.capture_invalid_responses = capture_invalid_responses

    def wait(self, seconds: float) -> None:
        if self.cancelled.wait(seconds):
            raise DecisionError("cancelled")

    def throttle(self) -> None:
        with self.rate_lock:
            now = time.monotonic()
            start = max(now, self.next_start)
            self.next_start = start + 1 / self.config.max_rps
        self.wait(max(0, start - time.monotonic()))

    def decide(self, payload: dict) -> tuple[Decision, dict]:
        body = canonical(payload)
        started = time.monotonic()
        for attempt in range(1, self.config.max_attempts + 1):
            self.throttle()
            self.budget.reserve(payload["model"], len(body))
            request = urllib.request.Request(
                self.config.base_url + "/decisions",
                data=body,
                headers={
                    "Authorization": "Bearer " + self.config.api_key,
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            failure = None
            retry_delay = min(2.0, 0.5 * 2 ** (attempt - 1))
            try:
                with self.opener.open(request, timeout=self.config.timeout) as response:
                    raw = response.read(2_000_001)
                    if len(raw) > 2_000_000:
                        raise DecisionError("response_too_large")
                    try:
                        decision = decode(raw, payload["questions"]["result"]["criteria"])
                    except DecisionError as error:
                        error.metadata = {"attempts": attempt, "payload_bytes": len(body)}
                        if self.capture_invalid_responses:
                            sanitized = (
                                raw.decode("utf-8", errors="replace")
                                .replace(self.config.api_key, "[REDACTED]")
                                .encode()
                            )
                            error.evidence = {
                                "response_sha256": hashlib.sha256(raw).hexdigest(),
                                "body_bytes": len(raw),
                                "body_text": sanitized[:32768].decode("utf-8", errors="ignore"),
                                "truncated": len(sanitized) > 32768,
                                "known_credential_redacted": self.config.api_key.encode() in raw,
                            }
                        raise
                    decision.request_id = response.headers.get("X-Request-ID")
                return decision, {
                    "attempts": attempt,
                    "latency_seconds": time.monotonic() - started,
                    "payload_bytes": len(body),
                }
            except urllib.error.HTTPError as error:
                status = error.code
                retry_after = error.headers.get("Retry-After", "")
                error.close()
                failure = DecisionError("http_error", status)
                failure.metadata = {"attempts": attempt, "payload_bytes": len(body)}
                if status not in {408, 429, 500, 502, 503, 504}:
                    raise failure from None
                if retry_after.isdigit():
                    requested_delay = int(retry_after)
                    if requested_delay > 10:
                        raise DecisionError("retry_after_exceeds_limit", status) from None
                    retry_delay = max(retry_delay, requested_delay)
            except (urllib.error.URLError, TimeoutError, OSError):
                failure = DecisionError("transport_or_timeout")
                failure.metadata = {"attempts": attempt, "payload_bytes": len(body)}
            if attempt == self.config.max_attempts:
                raise failure from None
            self.logger.warn(
                "Retrying decision request",
                model=payload["model"],
                attempt=attempt,
                failure=failure.kind,
                status=failure.status,
            )
            self.wait(retry_delay)
        raise DecisionError("retry_limit_exhausted")
