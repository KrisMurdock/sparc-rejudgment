"""Single-worker, append-only execution for frozen Chat Completions requests."""

import hashlib
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from .client import canonical
from .openweight_client import LogprobContractError

PERMANENT_HTTP_STATUSES = {400, 401, 403, 404, 422}
PERMANENT_CONTRACT_ERRORS = {"response_model_mismatch", "system_fingerprint_mismatch"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def load_prices(path: Path, models: tuple[str, ...]) -> tuple[dict, str]:
    raw = path.read_bytes()
    prices = json.loads(raw)
    if not isinstance(prices, dict) or set(prices) != set(models):
        raise ValueError("Prices must cover exactly the frozen candidate models")
    for model, entry in prices.items():
        if not isinstance(entry, dict) or set(entry) != {
            "currency",
            "input_per_million",
            "output_per_million",
        }:
            raise ValueError(f"Invalid price fields for {model}")
        if entry["currency"] not in {"CNY", "USD"}:
            raise ValueError(f"Unsupported currency for {model}")
        for key in ("input_per_million", "output_per_million"):
            value = entry[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"Invalid price for {model}")
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid price for {model}")
    return prices, _sha(raw)


def _cost(prices: dict, model: str, inputs: int, outputs: int, usd_cny: float) -> float:
    entry = prices[model]
    exchange = usd_cny if entry["currency"] == "USD" else 1.0
    return (
        exchange
        * (inputs * entry["input_per_million"] + outputs * entry["output_per_million"])
        / 1_000_000
    )


class Journal:
    def __init__(self, directory: Path, metadata: dict, requests: list[dict]):
        self.directory = directory
        self.requests = requests
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        directory.chmod(0o700)
        self.events_path = directory / "journal.jsonl"
        metadata_path = directory / "metadata.json"
        raw = canonical(metadata) + b"\n"
        if metadata_path.exists():
            if metadata_path.read_bytes() != raw:
                raise ValueError("Existing execution metadata differs; use a new output directory")
        else:
            with metadata_path.open("xb") as handle:
                handle.write(raw)
                handle.flush()
                os.fsync(handle.fileno())
            metadata_path.chmod(0o600)
        self.started, self.finished = read_events(self.events_path, requests)

    def append(self, event: dict) -> None:
        raw = canonical(event) + b"\n"
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        descriptor = os.open(self.events_path, flags, 0o600)
        with os.fdopen(descriptor, "ab", buffering=0) as handle:
            handle.write(raw)
            os.fsync(handle.fileno())
        if event["event"] == "start":
            self.started[event["index"]] = event
        else:
            self.finished[event["index"]] = event

    def close_interrupted(self) -> None:
        for index in sorted(set(self.started) - set(self.finished)):
            self.append(
                {
                    "event": "finish",
                    "index": index,
                    "request_sha256": self.requests[index]["request_sha256"],
                    "status": "unknown",
                    "error_code": "interrupted_before_result",
                    "timestamp": _now(),
                }
            )

    def charged_cost(self) -> float:
        return sum(
            max(start.get("reserved_cost_cny", 0), self.finished.get(index, {}).get("cost_cny", 0))
            for index, start in self.started.items()
        )


def read_events(path: Path, requests: list[dict]) -> tuple[dict, dict]:
    started, finished = {}, {}
    if not path.exists():
        return started, finished
    for raw in path.read_bytes().splitlines():
        event = json.loads(raw)
        index = event.get("index")
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(requests):
            raise ValueError("Journal contains an invalid plan index")
        if event.get("request_sha256") != requests[index]["request_sha256"]:
            raise ValueError("Journal request hash differs from frozen plan")
        if event.get("event") == "start" and index not in started:
            started[index] = event
        elif event.get("event") == "finish" and index in started and index not in finished:
            if event.get("status") not in {"ok", "error", "unknown"}:
                raise ValueError("Journal contains an invalid result status")
            finished[index] = event
        else:
            raise ValueError("Journal has a duplicate or out-of-order event")
    return started, finished


def execute(
    requests: list[dict],
    directory: Path,
    metadata: dict,
    client,
    *,
    max_calls: int,
    max_rps: float,
    prices: dict | None = None,
    max_cost_cny: float | None = None,
    usd_cny: float = 7.2,
    continue_on_failure: bool = False,
    stop_on_permanent_error: bool = False,
    max_consecutive_failures: int | None = None,
    expected_fingerprints: dict[str, str | None] | None = None,
) -> dict:
    if max_calls < 1 or not 0 < max_rps <= 2 or not math.isfinite(usd_cny) or usd_cny <= 0:
        raise ValueError("Invalid call, rate, or exchange limit")
    if (prices is None) != (max_cost_cny is None):
        raise ValueError("Prices and cost ceiling must both be supplied for a batch")
    if max_cost_cny is not None and (not math.isfinite(max_cost_cny) or max_cost_cny <= 0):
        raise ValueError("Invalid cost ceiling")
    if max_consecutive_failures is not None and (
        isinstance(max_consecutive_failures, bool)
        or not isinstance(max_consecutive_failures, int)
        or max_consecutive_failures < 1
    ):
        raise ValueError("Consecutive failure limit must be positive")
    if expected_fingerprints is not None and set(expected_fingerprints) != {
        row["model"] for row in requests
    }:
        raise ValueError("Expected fingerprints must cover every candidate model")
    journal = Journal(directory, metadata, requests)
    journal.close_interrupted()
    next_start = time.monotonic()
    stopped_reason = None
    consecutive_failures = 0
    for event in journal.finished.values():
        if event["status"] == "ok":
            consecutive_failures = 0
        else:
            consecutive_failures += 1
        if stop_on_permanent_error:
            if event.get("http_status") in PERMANENT_HTTP_STATUSES:
                stopped_reason = f"permanent_http_{event['http_status']}"
                break
            if event.get("error_code") in PERMANENT_CONTRACT_ERRORS:
                stopped_reason = f"permanent_contract_{event['error_code']}"
                break
    if stopped_reason is None and (
        max_consecutive_failures is not None and consecutive_failures >= max_consecutive_failures
    ):
        stopped_reason = "consecutive_failures"
    for index, row in enumerate(requests):
        if stopped_reason is not None:
            break
        if index in journal.started:
            continue
        if len(journal.started) >= max_calls:
            stopped_reason = "call_ceiling"
            break
        request = row["request"]
        reservation = 0.0
        if prices is not None:
            reservation = _cost(
                prices,
                row["model"],
                len(canonical(request)) + 4096,
                max(32, request["max_tokens"]),
                usd_cny,
            )
            if journal.charged_cost() + reservation > max_cost_cny:
                stopped_reason = "cost_ceiling"
                break
        time.sleep(max(0, next_start - time.monotonic()))
        next_start = time.monotonic() + 1 / max_rps
        journal.append(
            {
                "event": "start",
                "index": index,
                "request_sha256": row["request_sha256"],
                "reserved_cost_cny": reservation,
                "timestamp": _now(),
            }
        )
        started = time.monotonic()
        try:
            result = client.complete(request)
            if (
                expected_fingerprints is not None
                and result.get("system_fingerprint") != expected_fingerprints[row["model"]]
            ):
                error = LogprobContractError("system_fingerprint_mismatch")
                error.audit = {
                    "response_model": result.get("response_model"),
                    "system_fingerprint": result.get("system_fingerprint"),
                    "usage": result.get("usage"),
                }
                raise error
            usage = result.get("usage", {})
            if not all(
                isinstance(usage.get(key), int)
                and not isinstance(usage[key], bool)
                and usage[key] >= 0
                for key in ("prompt_tokens", "completion_tokens")
            ):
                raise LogprobContractError("missing_usage")
            cost = (
                _cost(
                    prices,
                    row["model"],
                    usage["prompt_tokens"],
                    usage["completion_tokens"],
                    usd_cny,
                )
                if prices is not None
                else 0.0
            )
            event = {
                "event": "finish",
                "index": index,
                "request_sha256": row["request_sha256"],
                "status": "ok",
                "result": result,
                "cost_cny": cost,
                "latency_seconds": time.monotonic() - started,
                "timestamp": _now(),
            }
        except Exception as error:
            gateway_error = {}
            response = getattr(error, "response", None)
            if response is not None:
                try:
                    body = response.json()
                except ValueError:
                    body = None
                detail = body.get("error") if isinstance(body, dict) else None
                if isinstance(detail, dict):
                    gateway_error = {
                        key: detail.get(key)
                        for key in ("code", "param", "type")
                        if isinstance(detail.get(key), (str, int))
                    }
            event = {
                "event": "finish",
                "index": index,
                "request_sha256": row["request_sha256"],
                "status": "error",
                "error_code": (
                    error.code if isinstance(error, LogprobContractError) else type(error).__name__
                ),
                "http_status": getattr(error, "status_code", None),
                "gateway_error": gateway_error,
                "audit": error.audit if isinstance(error, LogprobContractError) else {},
                "latency_seconds": time.monotonic() - started,
                "timestamp": _now(),
            }
        journal.append(event)
        if event["status"] == "ok":
            consecutive_failures = 0
        else:
            consecutive_failures += 1
            if stop_on_permanent_error:
                if event.get("http_status") in PERMANENT_HTTP_STATUSES:
                    stopped_reason = f"permanent_http_{event['http_status']}"
                    break
                if event.get("error_code") in PERMANENT_CONTRACT_ERRORS:
                    stopped_reason = f"permanent_contract_{event['error_code']}"
                    break
            if (
                max_consecutive_failures is not None
                and consecutive_failures >= max_consecutive_failures
            ):
                stopped_reason = "consecutive_failures"
                break
            if not continue_on_failure:
                stopped_reason = "first_failure"
                break
        if max_cost_cny is not None and journal.charged_cost() > max_cost_cny:
            stopped_reason = "cost_ceiling_exceeded_by_response"
            break
    summary = {
        "plan_sha256": metadata["plan_sha256"],
        "planned": len(requests),
        "attempted": len(journal.started),
        "ok": sum(event["status"] == "ok" for event in journal.finished.values()),
        "errors": sum(event["status"] == "error" for event in journal.finished.values()),
        "unknown": sum(event["status"] == "unknown" for event in journal.finished.values()),
        "reserved_or_reported_cost_cny": journal.charged_cost() if prices is not None else None,
        "stopped_reason": stopped_reason,
    }
    summary_path = directory / "summary.json"
    with summary_path.open("wb") as handle:
        handle.write(canonical(summary) + b"\n")
    summary_path.chmod(0o600)
    return summary
