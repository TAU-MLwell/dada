from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dada import (
    FEATURE_NAMES,
    ActiGraphCsvLoader,
    AllWindowsSelector,
    AnyMovementSelector,
    Recording,
    SwayFeatureExtractor,
    extract_recording,
)
from synthetic_data import synthetic_recording


@pytest.fixture(scope="module")
def rec() -> Recording:
    return Recording("P1", synthetic_recording(minutes=40, still_minutes=2), 30.0)


def test_defaults_use_every_window_and_skip_constant_ones(rec):
    out = extract_recording(rec)
    assert out.n_windows_total == out.n_windows_selected == 84  # 42 min of 30-s windows
    assert out.n_windows_used == 80  # the 4 constant windows (2 min idle) have no metrics
    assert out.person.size == 136 and out.person.notna().all()
    assert list(out.windows.columns) == ["start_sample", "start_s", *FEATURE_NAMES]


def test_selector_drops_constant_windows(rec):
    out = extract_recording(rec, selector=AnyMovementSelector(window_s=30.0))
    assert out.n_windows_total == 84 and out.n_windows_selected == out.n_windows_used == 80
    assert out.windows["start_s"].iloc[0] == pytest.approx(120.0)


def test_person_row_matches_direct_computation(rec):
    out = extract_recording(rec, selector=AnyMovementSelector())
    ext = SwayFeatureExtractor()
    win = AnyMovementSelector().select(rec.acc, rec.fs)
    direct = pd.DataFrame([ext.extract(w, fs=30.0).to_dict() for w in win.data])
    pd.testing.assert_frame_equal(out.windows[list(FEATURE_NAMES)], direct)


def test_parallel_windows_give_identical_results(rec):
    one = extract_recording(rec, workers=1)
    many = extract_recording(rec, workers=3, chunk_size=10)
    pd.testing.assert_frame_equal(one.windows, many.windows, check_exact=True)
    pd.testing.assert_series_equal(one.person, many.person, check_exact=True)


def test_parallel_windows_identical_for_a_loaded_file(actigraph_file):
    """The loader returns a Fortran-ordered array, unlike the in-memory fixture above."""
    rec = ActiGraphCsvLoader(fs=30.0).load(actigraph_file)
    assert rec.acc.flags.f_contiguous
    one = extract_recording(rec, workers=1)
    many = extract_recording(rec, workers=2, chunk_size=3)
    pd.testing.assert_frame_equal(one.windows, many.windows, check_exact=True)
    pd.testing.assert_series_equal(one.person, many.person, check_exact=True)


def test_row_for_a_cohort_table(rec):
    row = extract_recording(rec, selector=AllWindowsSelector(60.0)).row()
    assert row["participant"] == "P1" and row["n_windows_total"] == 42
    assert list(row.index[:4]) == ["participant", "n_windows_total", "n_windows_selected", "n_windows_used"]


def test_empty_selection():
    rec = Recording("P2", np.tile([0.0, 0.0, 1.0], (1800, 1)), 30.0)
    out = extract_recording(rec, selector=AnyMovementSelector())
    assert out.n_windows_total == 2 and out.n_windows_selected == 0 and out.n_windows_used == 0
    assert out.person.isna().all()


def test_arguments_are_checked(rec):
    with pytest.raises(ValueError):
        extract_recording(rec, workers=0)
