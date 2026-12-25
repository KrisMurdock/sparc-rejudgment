import gzip
import inspect
import json
import os
import re
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

SENSITIVE = re.compile(
    r"secret|password|authorization|api.?key|access.?token|refresh.?token|^token$",
    re.IGNORECASE,
)
SOURCE_ROOT = next(
    (parent for parent in Path(__file__).resolve().parents if (parent / ".git").exists()),
    Path(__file__).resolve().parent.parent,
)


class Logger:
    def __init__(self, directory: Path, values: dict, secrets: tuple[str, ...] = ()):
        self.path = directory / "sparc.log"
        directory.mkdir(parents=True, exist_ok=True)
        self.max_bytes = int(values.get("LOG_MAX_BYTES", "10485760"))
        self.max_days = int(values.get("LOG_MAX_DAYS", "7"))
        self.max_backups = int(values.get("LOG_MAX_BACKUPS", "5"))
        self.structured = values.get("LOG_FORMAT", "text") == "json"
        color = values.get("LOG_COLOR", "auto")
        self.color = not self.structured and (
            color in {"always", "force"} or (color == "auto" and sys.stdout.isatty())
        )
        if min(self.max_bytes, self.max_days, self.max_backups) < 1:
            raise ValueError("Log retention limits must be positive")
        self.secrets = tuple(secret for secret in secrets if secret)
        self.lock = threading.Lock()
        self.day = datetime.now().astimezone().date()

    def sanitize(self, value):
        if isinstance(value, dict):
            return {
                name: "[REDACTED]" if SENSITIVE.search(name) else self.sanitize(item)
                for name, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [self.sanitize(item) for item in value]
        if isinstance(value, str):
            for secret in self.secrets:
                value = value.replace(secret, "[REDACTED]")
            value = re.sub(r"\b(?:yl-sk|sk)-[A-Za-z0-9_-]+", "[REDACTED]", value)
            value = re.sub(r"Bearer\s+\S+", "Bearer [REDACTED]", value, flags=re.IGNORECASE)
            return value.replace("\x1b", "").replace("\n", " ").replace("\r", " ")
        return value

    def rotate(self, incoming: int) -> None:
        current_day = datetime.now().astimezone().date()
        if self.path.exists() and (
            self.path.stat().st_size + incoming > self.max_bytes or current_day != self.day
        ):
            archive = self.path.with_name(f"sparc.log.{time.time_ns()}.gz")
            with self.path.open("rb") as source, gzip.open(archive, "wb") as destination:
                while chunk := source.read(65536):
                    destination.write(chunk)
            self.path.unlink()
        self.day = current_day
        cutoff = time.time() - self.max_days * 86400
        backups = sorted(
            self.path.parent.glob("sparc.log.*.gz"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        for position, backup in enumerate(backups):
            if position >= self.max_backups or backup.stat().st_mtime < cutoff:
                backup.unlink()

    def emit(self, level: str, message: str, **attributes) -> None:
        frame = inspect.currentframe().f_back
        while (
            frame is not None
            and Path(frame.f_code.co_filename).resolve() == Path(__file__).resolve()
        ):
            frame = frame.f_back
        location = "unknown:0"
        if frame is not None:
            source = Path(frame.f_code.co_filename).resolve()
            try:
                source = source.relative_to(SOURCE_ROOT)
            except ValueError:
                source = Path(source.name)
            location = f"{source}:{frame.f_lineno}"
        del frame
        timestamp_ns = time.time_ns()
        instant = datetime.fromtimestamp(timestamp_ns // 10**9).astimezone()
        offset = instant.strftime("%z")
        timestamp = (
            instant.strftime("%Y-%m-%dT%H:%M:%S")
            + f".{timestamp_ns % 10**9:09d}{offset[:3]}:{offset[3:]}"
        )
        prefix = f"[{timestamp}] [{level}] [{location}] {self.sanitize(message)}"
        attributes = self.sanitize(attributes)
        if self.structured:
            line = json.dumps({"msg": prefix, **attributes}, ensure_ascii=False, allow_nan=False)
        else:
            line = prefix + " " + json.dumps(attributes, ensure_ascii=False, allow_nan=False)
        with self.lock:
            self.rotate(len((line + "\n").encode()))
            with self.path.open("a", encoding="utf-8") as output:
                output.write(line + "\n")
            os.chmod(self.path, 0o600)
            colors = {"DEBUG": "36", "INFO": "32", "WARN": "33", "ERROR": "31"}
            shown = f"\033[{colors[level]}m{line}\033[0m" if self.color else line
            print(shown, flush=True)

    def info(self, message: str, **attributes) -> None:
        self.emit("INFO", message, **attributes)

    def warn(self, message: str, **attributes) -> None:
        self.emit("WARN", message, **attributes)

    def error(self, message: str, **attributes) -> None:
        self.emit("ERROR", message, **attributes)
