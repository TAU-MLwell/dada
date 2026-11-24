"""Reading raw accelerometer recordings.

``Recording`` is the in-memory form every DADA stage works on: an (N, 3) array in g, its sampling
rate, a participant ID and, if known, the wall-clock start. ``RecordingLoader`` is the interface for
a file format. One format is implemented: ``ActiGraphCsvLoader``, the ActiGraph raw-data CSV export
(optionally gzipped) with X, Y and Z in g. Other formats can be added as further ``RecordingLoader``
subclasses (see ``OPEN_ISSUES.md``).
"""

from __future__ import annotations

import gzip
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Recording:
    """A raw triaxial recording in g."""

    participant: str
    acc: np.ndarray  # (N, 3)
    fs: float
    start: datetime | None = None  # wall-clock start, for calendar days; None -> days counted from sample 0


class RecordingLoader(ABC):
    """Load one raw recording from a file."""

    @abstractmethod
    def load(self, path: str | Path) -> Recording:
        """Read ``path``."""


class ActiGraphCsvLoader(RecordingLoader):
    """ActiGraph raw-data CSV export (``.csv`` or ``.csv.gz``): a text preamble, then X, Y, Z in g.

    - **Data start.** By default the preamble is detected: the data start at the first line whose
      first three comma-separated fields are numbers, so files with or without a column-header row
      both work. ``preamble_lines`` sets the number of lines to skip explicitly.
    - **Sampling rate.** ``fs`` is taken from the argument. If it is omitted, it is read from the
      preamble (ActiLife writes "... at 30 Hz ..." in the first line). If neither is available,
      ``load`` raises ``ValueError`` rather than assume a rate.
    - **Start time.** It is parsed from "Start Time" / "Start Date" lines when present, else
      ``None``.
    - **Participant ID.** It is the file-name prefix up to the first underscore or dot, unless
      ``id_pattern`` (a regular expression with one group) is given.

    Only the first three columns of the data block are read. A file with a leading timestamp column
    is not supported yet.
    """

    START_DATE = re.compile(r"Start\s+(?:Valid\s+)?Date\s+([0-9]{4}-[0-9]{2}-[0-9]{2}|[0-9/]+)")
    START_TIME = re.compile(r"Start\s+Time\s+([0-9]{2}:[0-9]{2}:[0-9]{2})")
    SAMPLE_RATE = re.compile(r"\bat\s+([0-9]+(?:\.[0-9]+)?)\s*Hz\b", re.IGNORECASE)
    MAX_PREAMBLE_LINES = 100

    def __init__(
        self, fs: float | None = None, preamble_lines: int | None = None, id_pattern: str | None = None
    ) -> None:
        if fs is not None and not fs > 0:
            raise ValueError(f"fs must be positive, got {fs}")
        self.fs = fs
        self.preamble_lines = preamble_lines
        self.id_pattern = re.compile(id_pattern) if id_pattern else None

    def participant_id(self, path: str | Path) -> str:
        """ID from the file name."""
        name = Path(path).name
        if self.id_pattern:
            m = self.id_pattern.search(name)
            if m:
                return m.group(1)
        return name.split("_")[0].split(".")[0]

    def load(self, path: str | Path) -> Recording:
        """See base class."""
        path = Path(path)
        head = self._head(path)
        skip = self.preamble_lines if self.preamble_lines is not None else self._data_start(head, path)
        preamble = "".join(head[:skip])
        fs = self.fs if self.fs is not None else self._sample_rate(preamble, path)
        acc = pd.read_csv(path, skiprows=skip, header=None, usecols=[0, 1, 2], dtype=np.float32)
        return Recording(self.participant_id(path), acc.to_numpy(), fs, self._start(preamble))

    def _head(self, path: Path) -> list[str]:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8", errors="ignore") as f:
            return [line for _, line in zip(range(self.MAX_PREAMBLE_LINES), f, strict=False)]

    @staticmethod
    def _is_data(line: str) -> bool:
        fields = [x.strip().strip('"') for x in line.split(",")[:3]]
        if len(fields) < 3:
            return False
        try:
            [float(x) for x in fields]
        except ValueError:
            return False
        return True

    def _data_start(self, head: list[str], path: Path) -> int:
        for i, line in enumerate(head):
            if self._is_data(line):
                return i
        raise ValueError(f"{path}: no numeric X,Y,Z row in the first {self.MAX_PREAMBLE_LINES} lines")

    def _sample_rate(self, preamble: str, path: Path) -> float:
        m = self.SAMPLE_RATE.search(preamble)
        if m is None:
            raise ValueError(
                f"{path}: the sampling rate is not stated in the file header; pass it explicitly, "
                "e.g. ActiGraphCsvLoader(fs=30.0)"
            )
        return float(m.group(1))

    def _start(self, preamble: str) -> datetime | None:
        d, t = self.START_DATE.search(preamble), self.START_TIME.search(preamble)
        if not (d and t):
            return None
        for fmt in ("%Y-%m-%d %H:%M:%S", "%m/%d/%Y %H:%M:%S", "%d/%m/%Y %H:%M:%S"):
            try:
                return datetime.strptime(f"{d.group(1)} {t.group(1)}", fmt)
            except ValueError:
                continue
        return None
