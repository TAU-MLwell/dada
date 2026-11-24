"""One recording -> per-window metrics and one person-level row.

``extract_recording`` cuts a ``Recording`` into windows (``WindowSelector``), computes the 17
metrics of every window (``SwayFeatureExtractor``) and summarises them across windows
(``WindowAggregator``). With ``workers > 1`` the windows are split into chunks of ``chunk_size``
and the chunks are processed in parallel processes; the result is identical to ``workers=1``.

Typical cost on one core is about 0.5-1 ms per 30-s window at 30 Hz, i.e. about a second per
recorded day. To process many recordings, parallelise across files rather than across windows
(see the README).
"""

from __future__ import annotations

import multiprocessing
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd

from dada.aggregate import DistributionAggregator, WindowAggregator
from dada.extractor import FEATURE_NAMES, SwayFeatureExtractor
from dada.io import Recording
from dada.windows import AllWindowsSelector, WindowSelector


@dataclass(frozen=True)
class RecordingFeatures:
    """The output of ``extract_recording`` for one recording."""

    participant: str
    person: pd.Series  # one value per person-level feature (136 with the default aggregator)
    windows: pd.DataFrame  # one row per selected window: start_sample, start_s and the 17 metrics
    n_windows_total: int  # complete windows in the recording
    n_windows_selected: int  # windows kept by the selector
    n_windows_used: int  # selected windows with finite metrics (e.g. not constant)

    def row(self) -> pd.Series:
        """Participant, window counts and person-level features as one row, for a cohort table."""
        head = pd.Series(
            {
                "participant": self.participant,
                "n_windows_total": self.n_windows_total,
                "n_windows_selected": self.n_windows_selected,
                "n_windows_used": self.n_windows_used,
            },
            dtype=object,
        )
        return pd.concat([head, self.person.astype(object)])


def extract_recording(
    rec: Recording,
    extractor: SwayFeatureExtractor | None = None,
    selector: WindowSelector | None = None,
    aggregator: WindowAggregator | None = None,
    window_s: float = 30.0,
    workers: int = 1,
    chunk_size: int = 256,
) -> RecordingFeatures:
    """Compute the per-window metrics and the person-level row of one recording.

    Args:
        rec: The recording (``Recording.acc`` is (N, 3) in g).
        extractor: Per-window metrics; default ``SwayFeatureExtractor()`` (the ``posturography`` preset).
        selector: Which windows to use; default ``AllWindowsSelector(window_s)`` (every window).
        aggregator: Person-level summary; default ``DistributionAggregator()`` (mean, SD, 6 percentiles).
        window_s: Window length for the default selector (a given ``selector`` uses its own).
        workers: Processes for the window loop; 1 runs in this process.
        chunk_size: Windows per task when ``workers > 1``.
    """
    extractor = extractor if extractor is not None else SwayFeatureExtractor()
    selector = selector if selector is not None else AllWindowsSelector(window_s)
    aggregator = aggregator if aggregator is not None else DistributionAggregator()
    if workers < 1 or chunk_size < 1:
        raise ValueError("workers and chunk_size must be >= 1")

    selected = selector.select(rec.acc, rec.fs)
    n_win = selected.data.shape[1] if selected.data.ndim == 3 else 0
    n_total = int(np.asarray(rec.acc).shape[0] // n_win) if n_win else 0
    metrics = _extract_all(extractor, selected.data, rec.fs, workers, chunk_size)

    windows = pd.DataFrame(metrics, columns=list(FEATURE_NAMES))
    windows.insert(0, "start_s", np.asarray(selected.starts, float) / rec.fs)
    windows.insert(0, "start_sample", np.asarray(selected.starts, int))
    values = windows[list(FEATURE_NAMES)]
    return RecordingFeatures(
        participant=rec.participant,
        person=aggregator.aggregate(values),
        windows=windows,
        n_windows_total=n_total,
        n_windows_selected=len(windows),
        n_windows_used=int(np.isfinite(values.to_numpy(float)).all(axis=1).sum()),
    )


def _extract_chunk(extractor: SwayFeatureExtractor, data: np.ndarray, fs: float) -> list[list[float]]:
    return [list(extractor.extract(w, fs=fs).to_dict().values()) for w in data]


def _limit_threads() -> None:
    """Keep each worker process single-threaded in BLAS, if threadpoolctl is installed."""
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        return
    threadpool_limits(1)


def _extract_all(
    extractor: SwayFeatureExtractor, data: np.ndarray, fs: float, workers: int, chunk_size: int
) -> Sequence[list[float]]:
    if len(data) == 0:
        return []
    if workers == 1 or len(data) <= chunk_size:
        return _extract_chunk(extractor, data, fs)
    chunks = [data[i : i + chunk_size] for i in range(0, len(data), chunk_size)]
    # "spawn" starts clean worker processes on every platform; forking a process whose BLAS has
    # started threads can deadlock.
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_limit_threads) as pool:
        parts = pool.map(_extract_chunk, [extractor] * len(chunks), chunks, [fs] * len(chunks))
        return [row for part in parts for row in part]
