"""Centralized logging for every SnackStack module."""

from __future__ import annotations

import logging
import os

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def setup_logger(name: str = "snackstack", level: str | None = None) -> logging.Logger:
    """Return a logger with a single console handler (safe to call repeatedly)."""
    root = logging.getLogger("snackstack")
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_FORMAT, datefmt="%H:%M:%S"))
        root.addHandler(handler)
        root.propagate = False
    root.setLevel((level or os.getenv("LOG_LEVEL", "INFO")).upper())
    return logging.getLogger(name)
