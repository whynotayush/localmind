# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""Privacy-safe structured logging utilities."""

from __future__ import annotations

import logging
import re
from pathlib import Path

_SECRET_PATTERN = re.compile(
    r"(?i)(api[_-]?key|token|secret|password|authorization|bearer)\s*[:=]\s*[^\s,;]+"
)


class PrivacyFilter(logging.Filter):
    """Redact credential-like patterns from log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = _SECRET_PATTERN.sub(r"\1=[REDACTED]", record.msg)
        return True


def configure_logging(level: str = "INFO", logs_dir: Path | None = None) -> logging.Logger:
    """Configure application logger without logging document content or secrets."""
    logger = logging.getLogger("localmind")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False

    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    privacy_filter = PrivacyFilter()

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    stream_handler.addFilter(privacy_filter)
    logger.addHandler(stream_handler)

    if logs_dir is not None:
        logs_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(logs_dir / "localmind.log", encoding="utf-8")
        file_handler.setFormatter(formatter)
        file_handler.addFilter(privacy_filter)
        logger.addHandler(file_handler)

    return logger
