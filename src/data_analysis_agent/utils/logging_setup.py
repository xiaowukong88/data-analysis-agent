"""Utility module for configuring project-wide logging."""

from __future__ import annotations

import logging
from typing import Optional

_LOGGER_INITIALIZED = False


def _initialize_logging(level: int = logging.INFO) -> None:
    """Initialize the root logging configuration once."""
    global _LOGGER_INITIALIZED
    if _LOGGER_INITIALIZED:
        return
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    _LOGGER_INITIALIZED = True


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """Return a logger configured with the global project settings.

    Args:
        name: Optional logger name; defaults to the root logger when omitted.

    Returns:
        Configured logger instance.
    """
    _initialize_logging()
    return logging.getLogger(name)
