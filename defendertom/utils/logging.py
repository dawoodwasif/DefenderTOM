"""Logging helpers: console + CSV metric logger."""
from __future__ import annotations

import csv
import logging
import os
import sys
from pathlib import Path
from typing import Any


def get_logger(name: str = "defendertom", level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(level)
    handler = logging.StreamHandler(sys.stdout)
    fmt = logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s",
                            datefmt="%H:%M:%S")
    handler.setFormatter(fmt)
    logger.addHandler(handler)
    logger.propagate = False
    return logger


class MetricLogger:
    """Append-only CSV metric logger.

    Each call to log() writes one row; columns are inferred from the first
    write. Missing keys in later writes become empty cells.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fieldnames: list[str] | None = None
        self._file = None
        self._writer = None

    def _open(self, fieldnames: list[str]) -> None:
        self._fieldnames = fieldnames
        self._file = open(self.path, "w", newline="")
        self._writer = csv.DictWriter(self._file, fieldnames=fieldnames)
        self._writer.writeheader()

    def log(self, **kwargs: Any) -> None:
        if self._writer is None:
            self._open(sorted(kwargs.keys()))
        # Fill missing keys with empty strings; ignore new keys.
        row = {k: kwargs.get(k, "") for k in self._fieldnames}
        self._writer.writerow(row)
        self._file.flush()

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None
