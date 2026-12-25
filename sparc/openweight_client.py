"""Strict single-token NLI probabilities from Chat Completions logprobs."""

import hashlib
import math

from .client import canonical

OPTION_LABELS = {"A": "entailment", "B": "neutral", "C": "contradiction"}


def response_model_matches(requested: str, returned: str | None) -> bool:
    return (
        isinstance(returned, str)
        and requested.split("/")[-1].casefold() == returned.split("/")[-1].casefold()
    )


class LogprobContractError(ValueError):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code
        self.audit = {}


def decode_logprobs(response: dict) -> dict:
    """Reject incomplete top-token sets instead of inventing missing probability mass."""
    try:
        (choice,) = response["choices"]
        (token,) = choice["logprobs"]["content"]
        generated = token["token"]
        if generated not in OPTION_LABELS or choice["message"]["content"] != generated:
            raise LogprobContractError("invalid_generated_option")
        if choice["message"].get("reasoning_content"):
            raise LogprobContractError("visible_reasoning_content")
        if (
            response.get("usage", {})
            .get("completion_tokens_details", {})
            .get("reasoning_tokens", 0)
        ):
            raise LogprobContractError("hidden_reasoning_tokens")
        completion_tokens = response.get("usage", {}).get("completion_tokens")
        if completion_tokens is not None and (
            isinstance(completion_tokens, bool) or completion_tokens != 1
        ):
            raise LogprobContractError("invalid_completion_token_count")
        selected = {}
        for item in token["top_logprobs"]:
            option = item["token"]
            if option not in OPTION_LABELS:
                continue
            logprob = item["logprob"]
            if (
                option in selected
                or not isinstance(logprob, (int, float))
                or isinstance(logprob, bool)
                or not math.isfinite(logprob)
                or logprob <= -1000
            ):
                raise LogprobContractError("invalid_option_logprob")
            selected[option] = logprob
        if set(selected) != set(OPTION_LABELS):
            raise LogprobContractError("missing_option_logprobs")
        maximum = max(selected.values())
        weights = {option: math.exp(value - maximum) for option, value in selected.items()}
        mass = sum(weights.values())
        probabilities = {OPTION_LABELS[option]: weights[option] / mass for option in OPTION_LABELS}
        usage = response.get("usage") or {}
        if not isinstance(usage, dict):
            raise LogprobContractError("invalid_usage")
        return {
            "choice": OPTION_LABELS[generated],
            "probabilities": probabilities,
            "response_model": response.get("model"),
            "system_fingerprint": response.get("system_fingerprint"),
            "usage": {
                key: usage[key]
                for key in ("prompt_tokens", "completion_tokens")
                if isinstance(usage.get(key), int) and not isinstance(usage[key], bool)
            },
            "response_sha256": hashlib.sha256(canonical(response)).hexdigest(),
        }
    except LogprobContractError:
        raise
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise LogprobContractError("malformed_logprob_response") from error


class OpenWeightClient:
    def __init__(self, base_url: str, api_key: str, timeout: float = 30):
        from openai import OpenAI

        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0)

    def complete(self, request: dict) -> dict:
        response = self.client.chat.completions.create(**request)
        raw = response.model_dump(exclude_none=True)
        try:
            result = decode_logprobs(raw)
            if not response_model_matches(request["model"], result["response_model"]):
                raise LogprobContractError("response_model_mismatch")
            return result
        except LogprobContractError as error:
            usage = raw.get("usage") or {}
            if not isinstance(usage, dict):
                usage = {}
            details = usage.get("completion_tokens_details") or {}
            if not isinstance(details, dict):
                details = {}
            choices = raw.get("choices") or []
            if not isinstance(choices, list):
                choices = []
            error.audit = {
                "response_model": raw.get("model"),
                "system_fingerprint": raw.get("system_fingerprint"),
                "response_sha256": hashlib.sha256(canonical(raw)).hexdigest(),
                "usage": {
                    key: usage[key]
                    for key in ("prompt_tokens", "completion_tokens")
                    if isinstance(usage.get(key), int) and not isinstance(usage[key], bool)
                },
                "reasoning_tokens": details.get("reasoning_tokens"),
                "has_reasoning_content": any(
                    isinstance(choice.get("message"), dict)
                    and bool(choice["message"].get("reasoning_content"))
                    for choice in choices
                    if isinstance(choice, dict)
                ),
            }
            raise
