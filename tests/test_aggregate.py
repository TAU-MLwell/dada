from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dada import FEATURE_NAMES, PERCENTILES, DistributionAggregator, SwayFeatureExtractor


def _windows(n: int = 20, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.random((n, len(FEATURE_NAMES))), columns=list(FEATURE_NAMES))


def test_produces_136_columns():
    row = DistributionAggregator().aggregate(_windows())
    assert row.size == 17 * 8


def test_statistics_values():
    w = _windows()
    row = DistributionAggregator(ddof=1).aggregate(w)
    assert row["RMS_means"] == pytest.approx(w["RMS"].mean())
    assert row["RMS_stds"] == pytest.approx(w["RMS"].std(ddof=1))
    assert row["RMS_percentile_95"] == pytest.approx(np.percentile(w["RMS"], 95))


def test_nonfinite_windows_are_ignored():
    w = _windows()
    w.loc[0, "F50"] = np.nan
    row = DistributionAggregator().aggregate(w)
    assert row["F50_means"] == pytest.approx(w["F50"].iloc[1:].mean())


def test_per_subject_and_from_features():
    w = _windows(10)
    w["sid"] = [1] * 5 + [2] * 5
    out = DistributionAggregator().aggregate_subjects(w, "sid")
    assert list(out.index) == [1, 2]
    rng = np.random.default_rng(1)
    feats = [SwayFeatureExtractor.posturography().extract(rng.standard_normal((3, 120))) for _ in range(4)]
    assert DistributionAggregator().aggregate_features(feats).size == 136


def test_column_names_follow_the_documented_scheme():
    """{metric}_means, {metric}_stds, then {metric}_percentile_{p}, metric by metric in FEATURE_NAMES order."""
    produced = list(DistributionAggregator().aggregate(_windows()).index)
    expected = [
        c for m in FEATURE_NAMES for c in (f"{m}_means", f"{m}_stds", *(f"{m}_percentile_{p}" for p in PERCENTILES))
    ]
    assert produced == expected
    assert produced[:3] == ["MedianX_MAD_means", "MedianX_MAD_stds", "MedianX_MAD_percentile_5"]
