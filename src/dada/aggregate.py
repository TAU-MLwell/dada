"""Person-level aggregation of per-window metrics (17 metrics x 8 statistics = 136 columns).

Each metric is summarised across a person's windows by its mean, standard deviation and the 5th,
15th, 50th, 85th, 95th and 99th percentiles. Columns are named ``{metric}_means``,
``{metric}_stds`` and ``{metric}_percentile_{p}``. Non-finite window values (for example windows
without a defined spectrum) are ignored. The standard deviation uses ``ddof`` (default 0, the
``numpy`` default).
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from dada.extractor import COMPACT_FEATURE_NAMES, FEATURE_NAMES, SwayFeatures
from dada.registry import Component, component, param, stage

PERCENTILES: tuple[int, ...] = (5, 15, 50, 85, 95, 99)


@stage("aggregator", group="dada.aggregators")
class WindowAggregator(Component):
    """Collapse a subject's per-window metrics into one row."""

    @abstractmethod
    def aggregate(self, windows: pd.DataFrame) -> pd.Series:
        """``windows`` has one row per window and one column per metric."""

    def aggregate_features(self, windows: Iterable[SwayFeatures], compact: bool = False) -> pd.Series:
        """Aggregate ``SwayFeatures`` objects directly (all 17 metrics, or the 8 compact ones)."""
        if compact:
            return self.aggregate(pd.DataFrame([w.compact() for w in windows], columns=list(COMPACT_FEATURE_NAMES)))
        return self.aggregate(pd.DataFrame([w.to_dict() for w in windows], columns=list(FEATURE_NAMES)))

    def aggregate_subjects(self, windows: pd.DataFrame, subject_col: str) -> pd.DataFrame:
        """Aggregate a long table (one row per window) into one row per subject."""
        metrics = windows.drop(columns=[subject_col])
        return pd.DataFrame({sid: self.aggregate(g) for sid, g in metrics.groupby(windows[subject_col])}).T


@component("distribution")
@dataclass(eq=False)
class DistributionAggregator(WindowAggregator):
    """Mean, SD and six percentiles of each metric across windows."""

    percentiles: tuple[int, ...] = param(PERCENTILES, doc="percentiles of each metric, in 0-100")
    ddof: int = param(0, doc="delta degrees of freedom of the standard deviation", ge=0)

    def aggregate(self, windows: pd.DataFrame) -> pd.Series:
        """See base class."""
        out: dict[str, float] = {}
        for name in windows.columns:
            v = windows[name].to_numpy(float)
            v = v[np.isfinite(v)]
            empty = v.size == 0
            out[f"{name}_means"] = np.nan if empty else float(v.mean())
            out[f"{name}_stds"] = np.nan if v.size <= self.ddof else float(v.std(ddof=self.ddof))
            for p in self.percentiles:
                out[f"{name}_percentile_{p}"] = np.nan if empty else float(np.percentile(v, p))
        return pd.Series(out)
