from __future__ import annotations

import numpy as np
import pytest

from dada import FEATURE_NAMES, SwayFeatureExtractor
from dada.components import PublishedSpectralStatistics, Spectrum, SummedAxisSpectrum

FS = 30.0


def _walk(seed: int, n: int = 300) -> np.ndarray:
    """Synthetic hip-like walking window, (3, n): ~1.8 Hz step rhythm, harmonics, noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / FS
    f = 1.6 + 0.4 * rng.random()
    v = 2.0 * np.sin(2 * np.pi * f * t) + 0.6 * np.sin(4 * np.pi * f * t + rng.random())
    ap = 1.0 * np.sin(2 * np.pi * f * t + 1.0) + 0.3 * np.cos(2 * np.pi * 0.5 * f * t)
    ml = 0.5 * np.sin(np.pi * f * t + 0.3)
    sig = np.vstack([v, ap, ml]) + 0.2 * rng.standard_normal((3, n))
    sig[0] += 9.81
    return sig


def _rotation(seed: int) -> np.ndarray:
    q, r = np.linalg.qr(np.random.default_rng(seed).standard_normal((3, 3)))
    return q * np.sign(np.diag(r))


def test_default_is_posturography():
    a = SwayFeatureExtractor().extract(_walk(1), fs=FS).to_dict()
    b = SwayFeatureExtractor.posturography().extract(_walk(1), fs=FS).to_dict()
    assert a == b


@pytest.mark.parametrize("seed", range(5))
def test_spectrum_is_sign_and_rotation_invariant(seed):
    rng = np.random.default_rng(seed)
    x, z = rng.standard_normal((2, 256))
    est = SummedAxisSpectrum()
    ref = est.estimate(x, z, FS).power
    theta = rng.uniform(0, 2 * np.pi)
    xr, zr = np.cos(theta) * x - np.sin(theta) * z, np.sin(theta) * x + np.cos(theta) * z
    np.testing.assert_allclose(est.estimate(x, -z, FS).power, ref, rtol=1e-10)
    np.testing.assert_allclose(est.estimate(xr, zr, FS).power, ref, rtol=1e-10)


@pytest.mark.parametrize("seed", range(5))
def test_features_invariant_to_device_orientation(seed):
    """A rigid rotation of the sensor must not change any feature."""
    w = _walk(seed)
    ext = SwayFeatureExtractor.posturography()
    ref = ext.extract(w, fs=FS).to_dict()
    got = ext.extract(_rotation(100 + seed) @ w, fs=FS).to_dict()
    for name in FEATURE_NAMES:
        np.testing.assert_allclose(got[name], ref[name], rtol=1e-6, atol=1e-9, err_msg=name)


def test_published_statistics_on_known_spectrum():
    freqs = np.array([0.5, 1.0, 2.0, 4.0])
    s = Spectrum(freqs, np.array([0.0, 1.0, 1.0, 0.0]), 0.5)
    stats = PublishedSpectralStatistics()
    assert stats.quantile_frequency(s, 0.5) == 1.0
    assert stats.quantile_frequency(s, 0.95) == 2.0
    assert stats.centroid(s) == pytest.approx(np.sqrt((1.0 + 4.0) / 2.0))
    assert stats.power(s) == pytest.approx(2.0 * 0.5)
    # Pure tone: no dispersion.
    assert stats.dispersion(Spectrum(freqs, np.array([0.0, 0.0, 1.0, 0.0]), 0.5)) == pytest.approx(0.0, abs=1e-7)


def test_pure_tone_peaks_at_tone():
    n, f0 = 600, 2.0
    t = np.arange(n) / FS
    s = SummedAxisSpectrum().estimate(np.sin(2 * np.pi * f0 * t), np.cos(2 * np.pi * f0 * t), FS)
    stats = PublishedSpectralStatistics()
    assert stats.quantile_frequency(s, 0.5) == pytest.approx(f0, abs=FS / n)
    assert stats.centroid(s) == pytest.approx(f0, rel=0.05)


@pytest.mark.parametrize("amp", [0.01, 0.1, 1.0])
def test_pwr_is_power_in_g2(amp):
    """PWR = sum G(f) df: a tone of amplitude A on each in-plane axis has power A^2/2 per axis."""
    n, f0 = 900, 2.0  # f0 on a frequency bin: no leakage outside the retained band
    t = np.arange(n) / FS
    x, z = amp * np.sin(2 * np.pi * f0 * t), amp * np.cos(2 * np.pi * f0 * t)
    s = SummedAxisSpectrum().estimate(x, z, FS).above(0.05)
    assert PublishedSpectralStatistics().power(s) == pytest.approx(amp**2, rel=1e-3)


@pytest.mark.parametrize("value", [[0.0, 0.0, 1.0], [0.07, 0.191, -0.977]])
def test_constant_window_returns_nan(value):
    """No recorded change: no plane and no spectrum, so every metric is NaN (not round-off values)."""
    w = np.tile(np.asarray(value, np.float32), (900, 1))
    f = SwayFeatureExtractor().extract(w, fs=FS)
    assert all(np.isnan(v) for v in f.to_dict().values())
    assert f.window_seconds == pytest.approx(30.0)


def test_window_shape_is_checked():
    with pytest.raises(ValueError, match="window"):
        SwayFeatureExtractor().extract(np.zeros((100, 2)), fs=FS)


def test_median_distance_invariance_domain():
    """MedianDistance is sign-invariant but, via its coordinate-wise median, not in-plane-rotation invariant."""
    rng = np.random.default_rng(0)
    x, z = rng.standard_normal((2, 300)) * [[2.0], [1.0]] + rng.exponential(1.0, (2, 300))

    def median_distance(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.median(np.hypot(a - np.median(a), b - np.median(b))))

    th = 0.7
    xr, zr = np.cos(th) * x - np.sin(th) * z, np.sin(th) * x + np.cos(th) * z
    assert median_distance(x, -z) == pytest.approx(median_distance(x, z))
    assert median_distance(xr, zr) != pytest.approx(median_distance(x, z), rel=1e-3)
