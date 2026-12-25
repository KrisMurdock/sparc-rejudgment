import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

MODELS = (
    "aliyun/decision-model",
    "azure/Decision-1.1",
    "azure/gpt-6-luna-decision",
)
INPUT_PRICES = {
    MODELS[0]: (0.30, "CNY"),
    MODELS[1]: (0.042, "USD"),
    MODELS[2]: (0.10, "USD"),
}


def environment(env_file: Path | None) -> dict[str, str]:
    values = {}
    if env_file is not None:
        if not env_file.is_file():
            raise ValueError("Environment file does not exist")
        for raw in env_file.read_text().splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            name, separator, value = line.partition("=")
            if not separator or not name.strip():
                raise ValueError("Environment file contains an invalid assignment")
            values[name.strip()] = value.strip().strip("\"'")
    values.update(os.environ)
    return values


@dataclass(frozen=True)
class Config:
    base_url: str
    api_key: str
    timeout: float = 30
    max_attempts: int = 2
    max_rps: float = 2
    workers: int = 2
    max_calls: int = 600
    max_cost_cny: float = 5
    usd_cny: float = 7.2

    @classmethod
    def load(cls, values: dict[str, str]) -> "Config":
        try:
            config = cls(
                base_url=values.get("SPARC_BASE_URL", "").rstrip("/"),
                api_key=values.get("SPARC_API_KEY", ""),
                timeout=float(values.get("SPARC_TIMEOUT", "30")),
                max_attempts=int(values.get("SPARC_MAX_ATTEMPTS", "2")),
                max_rps=float(values.get("SPARC_MAX_RPS", "2")),
                workers=int(values.get("SPARC_WORKERS", "2")),
                max_calls=int(values.get("SPARC_MAX_CALLS", "600")),
                max_cost_cny=float(values.get("SPARC_MAX_COST_CNY", "5")),
                usd_cny=float(values.get("SPARC_USD_CNY", "7.2")),
            )
        except ValueError as error:
            raise ValueError("Configuration contains an invalid number") from error
        config.validate()
        return config

    def validate(self) -> None:
        parsed = urlsplit(self.base_url)
        local = parsed.hostname in {"localhost", "127.0.0.1", "::1"}
        if not parsed.hostname or parsed.scheme not in {"http", "https"}:
            raise ValueError("A valid API base URL is required")
        if parsed.scheme != "https" and not local:
            raise ValueError("Non-local API connections require HTTPS")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("API base URL must not contain credentials, a query or a fragment")
        if not self.api_key:
            raise ValueError("SPARC_API_KEY is required")
        if not 0 < self.timeout <= 120 or not 1 <= self.max_attempts <= 3:
            raise ValueError("Timeout or retry limit is outside the allowed range")
        if not 0 < self.max_rps <= 20 or not 1 <= self.workers <= 4:
            raise ValueError("Rate or concurrency is outside the allowed range")
        if self.max_calls < 1 or self.max_cost_cny <= 0 or self.usd_cny <= 0:
            raise ValueError("Positive call, cost and exchange-rate limits are required")

    def public(self) -> dict:
        return {name: value for name, value in vars(self).items() if name != "api_key"}
