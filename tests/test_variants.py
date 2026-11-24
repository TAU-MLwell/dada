"""Tests for the design-ablation components: zero-phase filter, gravity frame, compact set."""

from __future__ import annotations

import numpy as np
import pytest

from dada import COMPACT_FEATURE_NAMES, FEATURE_NAMES, DistributionAggregator, SwayFeatureExtractor
from dada.components import (
    ButterworthLowPass,
    GravityHorizontalProjector,
    IdentityFilter,
    PCAPlaneProjector,
    ZeroPhaseButterworthLowPass,
)

FS = 30.0


def _walk(seed: int, n: int = 300) -> np.ndarray:
    """Synthetic hip-like walking window, (3, n), with gravity on the first axis."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / FS
    f = 1.6 + 0.4 * rng.random()
    v = 0.3 * np.sin(2 * np.pi * f * t) + 0.1 * np.sin(4 * np.pi * f * t + rng.random())
    ap = 0.2 * np.sin(2 * np.pi * f * t + 1.0) + 0.05 * np.cos(2 * np.pi * 0.5 * f * t)
    ml = 0.1 * np.sin(np.pi * f * t + 0.3)
    sig = np.vstack([v, ap, ml]) + 0.02 * rng.standard_normal((3, n))
    sig[0] += 1.0  # gravity, in g
    return sig


def _rotation(seed: int) -> np.ndarray:
    q, r = np.linalg.qr(np.random.default_rng(seed).standard_normal((3, 3)))
    return q * np.sign(np.diag(r))


# ---------------------------------------------------------------- zero-phase filter


def test_zero_phase_filter_has_no_lag_where_causal_one_does():
    t = np.arange(600) / FS
    x = np.sin(2 * np.pi * 1.0 * t)
    mid = slice(150, 450)  # away from edge effects

    def lag(y: np.ndarray) -> int:
        c = np.correlate(y[mid] - y[mid].mean(), x[mid] - x[mid].mean(), mode="full")
        return int(np.argmax(c) - (mid.stop - mid.start - 1))

    assert lag(ZeroPhaseButterworthLowPass(cutoff_hz=3.5).apply(x, FS)) == 0
    assert lag(ButterworthLowPass(cutoff_hz=3.5).apply(x, FS)) > 0


def test_zero_phase_filter_passes_low_and_removes_high_frequencies():
    t = np.arange(900) / FS
    low, high = np.sin(2 * np.pi * 1.0 * t), np.sin(2 * np.pi * 8.0 * t)
    y = ZeroPhaseButterworthLowPass(cutoff_hz=3.5).apply(low + high, FS)
    mid = slice(100, 800)
    assert np.std(y[mid] - low[mid]) < 0.02


def test_zero_phase_filter_rejects_cutoff_above_nyquist():
    with pytest.raises(ValueError, match="cutoff"):
        ZeroPhaseButterworthLowPass(cutoff_hz=20.0).apply(np.zeros(100), FS)


# ---------------------------------------------------------------- gravity frame


def test_gravity_projection_is_orthogonal_to_gravity():
    """A signal that varies only along gravity has (numerically) no horizontal component."""
    t = np.arange(300) / FS
    w = np.zeros((3, 300))
    w[0] = 1.0 + 0.3 * np.sin(2 * np.pi * 2.0 * t)  # vertical only
    w[1] = 0.05 * np.sin(2 * np.pi * 1.0 * t)  # small horizontal part
    p = GravityHorizontalProjector().project(w)
    horizontal = w[1] - w[1].mean()
    np.testing.assert_allclose(np.abs(p.x), np.abs(horizontal), atol=1e-10)
    assert np.max(np.abs(p.z)) < 1e-10


def test_gravity_projection_requires_gravity():
    w = _walk(0)
    with pytest.raises(ValueError, match="gravity"):
        GravityHorizontalProjector().project(w - w.mean(axis=1, keepdims=True))


@pytest.mark.parametrize("seed", range(5))
def test_gravity_horizontal_invariant_to_sensor_orientation(seed):
    w = _walk(seed)
    ext = SwayFeatureExtractor.gravity_horizontal()
    ref = ext.extract(w, fs=FS).to_dict()
    got = ext.extract(_rotation(200 + seed) @ w, fs=FS).to_dict()
    for name in FEATURE_NAMES:
        if name in {"MedianX_MAD", "MedianZ_MAD", "MedianDistance"}:
            continue  # defined on axes that are only unique up to sign; covered elsewhere
        np.testing.assert_allclose(got[name], ref[name], rtol=1e-6, atol=1e-9, err_msg=name)


def test_gravity_and_pca_planes_differ_on_walking():
    """The PCA plane keeps the vertical gait signal; the horizontal plane excludes it."""
    w = _walk(1)
    pca = SwayFeatureExtractor.variant(PCAPlaneProjector(), IdentityFilter()).extract(w, fs=FS)
    hor = SwayFeatureExtractor.variant(GravityHorizontalProjector(), IdentityFilter()).extract(w, fs=FS)
    assert pca.rms > hor.rms


# ---------------------------------------------------------------- variants and compact set


@pytest.mark.parametrize("cutoff", [3.5, 6.0, 10.0])
def test_f95_follows_filter_cutoff_on_broadband_signal(cutoff):
    """On a broadband signal, F95 sits just below the low-pass cutoff: it then describes the filter."""
    rng = np.random.default_rng(0)
    w = rng.standard_normal((3, 600)) * 0.1
    w[0] += 1.0
    f = SwayFeatureExtractor.variant(PCAPlaneProjector(), ZeroPhaseButterworthLowPass(cutoff_hz=cutoff)).extract(w)
    assert 0.6 * cutoff < f.f95 <= cutoff


def test_compact_set_values_and_ranges():
    f = SwayFeatureExtractor.posturography().extract(_walk(2), fs=FS)
    c = f.compact()
    assert tuple(c) == COMPACT_FEATURE_NAMES
    assert c["RMS"] == f.rms
    assert c["PathRate"] == pytest.approx(f.path / 10.0)
    assert 0.0 <= c["Anisotropy"] <= 1.0
    assert 0.0 <= c["OutOfPlaneShare"] <= 1.0 / 3.0 + 1e-12


@pytest.mark.parametrize("seed", range(3))
def test_compact_set_invariant_to_sensor_orientation(seed):
    w = _walk(seed)
    ext = SwayFeatureExtractor.variant(PCAPlaneProjector(), ZeroPhaseButterworthLowPass(cutoff_hz=8.0))
    ref = ext.extract(w, fs=FS).compact()
    got = ext.extract(_rotation(300 + seed) @ w, fs=FS).compact()
    for name in COMPACT_FEATURE_NAMES:
        np.testing.assert_allclose(got[name], ref[name], rtol=1e-6, atol=1e-9, err_msg=name)


def test_path_rate_roughly_independent_of_sampling_rate():
    def window(fs: float) -> np.ndarray:
        t = np.arange(int(10 * fs)) / fs
        w = np.vstack(
            [np.sin(2 * np.pi * 1.8 * t), 0.5 * np.sin(2 * np.pi * 3.6 * t + 1), 0.3 * np.cos(np.pi * 1.8 * t)]
        )
        w[0] += 1.0
        return w

    ext = SwayFeatureExtractor.variant(PCAPlaneProjector(), IdentityFilter())
    r30 = ext.extract(window(30.0), fs=30.0).compact()["PathRate"]
    r100 = ext.extract(window(100.0), fs=100.0).compact()["PathRate"]
    assert r30 == pytest.approx(r100, rel=0.05)


def test_compact_aggregation_has_64_columns():
    ext = SwayFeatureExtractor.posturography()
    feats = [ext.extract(_walk(s), fs=FS) for s in range(5)]
    row = DistributionAggregator().aggregate_features(feats, compact=True)
    assert row.size == len(COMPACT_FEATURE_NAMES) * 8 == 64


def test_std_threshold_selector_keeps_windows_above_threshold():
    from dada.windows import StdThresholdSelector, gait_likeness

    fs = 30.0
    rest = np.tile([0.0, 0.0, 1.0], (900, 1)) + 0.01 * np.random.default_rng(0).standard_normal((900, 3))
    t = np.arange(900) / fs
    walk = rest.copy()
    walk[:, 2] += 0.3 * np.sin(2 * np.pi * 1.8 * t)
    sel = StdThresholdSelector(window_s=30.0, sd_threshold_g=0.1).select(np.vstack([rest, walk, rest]), fs)
    assert list(sel.starts) == [900]
    g = gait_likeness(sel)
    assert g.step_regularity[0] > 0.9 and g.cadence_band_share[0] > 0.9


def test_any_movement_selector_drops_only_constant_windows():
    """A window is dropped only when no change was recorded on any axis."""
    from dada.windows import AnyMovementSelector, StdThresholdSelector

    fs = 30.0
    flat = np.tile([0.0, 0.0, 1.0], (900, 1))  # device still (e.g. idle-sleep fill)
    tiny = flat.copy()
    tiny[450, 0] += 0.003  # one quantization step on one axis
    quiet = flat + 0.005 * np.random.default_rng(1).standard_normal((900, 3))
    acc = np.vstack([flat, tiny, quiet, flat, flat[:100]])  # trailing partial window is dropped
    sel = AnyMovementSelector(window_s=30.0).select(acc, fs)
    assert list(sel.starts) == [900, 1800]
    assert sel.data.shape == (2, 900, 3)
    # An SD threshold of 0.1 g, by contrast, drops both low-movement windows.
    assert StdThresholdSelector(window_s=30.0, sd_threshold_g=0.1).select(acc, fs).starts.size == 0
