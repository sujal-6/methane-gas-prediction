"""One-call logging setup for entry points. Importing this module has no side effects."""

from __future__ import annotations

import logging
from pathlib import Path

_FORMAT = "[%(asctime)s] %(levelname)s %(name)s - %(message)s"


def configure_logging(level: int = logging.INFO, log_file: str | Path | None = None) -> None:
    """Attach console (and optionally file) handlers to the package logger, once."""
    logger = logging.getLogger("methane_prediction")
    logger.setLevel(level)
    if logger.handlers:
        return

    formatter = logging.Formatter(_FORMAT)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file is not None:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(path)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
