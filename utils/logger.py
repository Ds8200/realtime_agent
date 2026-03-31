"""
Centralised logging setup using loguru.

Call setup_logger() once at application startup (in main.py).
All other modules obtain a bound logger via get_logger(__name__).

Two sinks are created:
  • Console  – coloured, human-readable, level = LOG_LEVEL setting
  • events.log – all INFO+ messages, rotated at 10 MB, kept 14 days
  • errors.log  – ERROR+ messages only, rotated at 10 MB, kept 14 days

Both file sinks use structured plain-text format for easy grep / aggregation.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

from loguru import logger

from config.constants import (
    LOG_FORMAT_CONSOLE,
    LOG_FORMAT_FILE,
    LOG_ROTATION,
    LOG_RETENTION,
)


def setup_logger(log_level: str = "INFO", logs_dir: Optional[Path] = None) -> None:
    """
    Configure all loguru sinks.

    Should be called exactly once at process startup before any other
    module imports are used for logging.

    Args:
        log_level: Minimum level for console output ("DEBUG", "INFO", etc.).
        logs_dir:  Directory where log files are written.  Created if absent.
    """
    logger.remove()  # remove default stderr sink

    # ── Console sink ────────────────────────────────────────────────────────
    logger.add(
        sys.stdout,
        level=log_level.upper(),
        format=LOG_FORMAT_CONSOLE,
        colorize=True,
        enqueue=True,   # thread-safe, non-blocking
        backtrace=True,
        diagnose=True,
    )

    if logs_dir is not None:
        logs_dir = Path(logs_dir)
        logs_dir.mkdir(parents=True, exist_ok=True)

        # ── events.log (INFO+) ───────────────────────────────────────────────
        logger.add(
            logs_dir / "events.log",
            level="INFO",
            format=LOG_FORMAT_FILE,
            rotation=LOG_ROTATION,
            retention=LOG_RETENTION,
            encoding="utf-8",
            enqueue=True,
            backtrace=True,
            diagnose=False,  # hide variable values from file logs (security)
        )

        # ── errors.log (ERROR+) ──────────────────────────────────────────────
        logger.add(
            logs_dir / "errors.log",
            level="ERROR",
            format=LOG_FORMAT_FILE,
            rotation=LOG_ROTATION,
            retention=LOG_RETENTION,
            encoding="utf-8",
            enqueue=True,
            backtrace=True,
            diagnose=True,  # full variable dump on errors is acceptable
        )

    logger.info("Logger initialised | level={} | logs_dir={}", log_level, logs_dir)


def get_logger(name: str):  # type: ignore[return]
    """
    Return a loguru logger bound with the given module name context.

    Usage:
        log = get_logger(__name__)
        log.info("Something happened | key={}", value)
    """
    return logger.bind(name=name)
