"""Synthetic ActiGraph raw CSV files and recordings for the tests (no real data)."""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np

FS = 30.0


def write_actigraph_csv(
    path: Path,
    acc: np.ndarray,
    *,
    start: str = "00:00:00",
    date: str = "2020-01-12",
    rate_in_header: bool = False,
    column_header: bool = True,
) -> Path:
    """Write ``acc`` ((N, 3), g) as an ActiGraph raw CSV export (gzipped if the name ends in .gz)."""
    first = "------------ Data File Created By ActiGraph GT3X+ ActiLife" + (" at 30 Hz" if rate_in_header else "")
    pre = [
        f'"{first} ---------","",""',
        '"Serial Number: TEST","",""',
        f'"Start Time {start}","",""',
        f'"Start Date {date}","",""',
        '"Epoch Period (hh:mm:ss) 00:00:00","",""',
        '"Download Time 10:00:00","",""',
        '"Download Date 2020-01-20","",""',
        '"Current Memory Address: 0","",""',
        '"Current Battery Voltage: 4.0     Mode = 12","",""',
        '"--------------------------------------------------","",""',
    ]
    if column_header:
        pre.append('"Accelerometer X","Accelerometer Y","Accelerometer Z"')
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt") as f:
        f.write("\n".join(pre) + "\n")
        np.savetxt(f, acc, fmt="%.4f", delimiter=",")
    return path


def synthetic_recording(minutes: float = 10.0, seed: int = 0, still_minutes: float = 1.0) -> np.ndarray:
    """(N, 3) in g: a constant still period (idle device), then quiet standing with walking bouts."""
    rng = np.random.default_rng(seed)
    n_still, n = int(still_minutes * 60 * FS), int(minutes * 60 * FS)
    t = np.arange(n) / FS
    acc = np.tile([0.0, 0.0, 1.0], (n, 1)) + 0.005 * rng.standard_normal((n, 3))
    walking = (np.floor(t / 60) % 2 == 0) & (t % 60 < 40)
    f = 1.8 + 0.05 * rng.standard_normal()
    gait = np.column_stack(
        [0.15 * np.sin(2 * np.pi * f * t + 0.8), 0.08 * np.sin(np.pi * f * t), 0.25 * np.sin(2 * np.pi * f * t)]
    )
    acc[walking] += gait[walking]
    still = np.tile([0.0, 0.0, 1.0], (n_still, 1))
    return np.vstack([still, acc])
