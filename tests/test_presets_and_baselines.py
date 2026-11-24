"""Presets, eigenvector-sign invariance and the simpler orientation-free baselines."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from dada import SwayFeatureExtractor
from dada.baselines import BASELINE_FEATURE_NAMES, BaselineExtractor
from dada.components import FlippedPlaneProjector, PCAPlaneProjector, ZeroPhaseButterworthLowPass

FS = 30.0


def _active(seed: int, n: int = 900, tilt_deg: float = 0.0) -> np.ndarray:
    """Synthetic (n, 3) active window in g: gait-like oscillation, a slow tilt and noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / FS
    f = 1.6 + 0.4 * rng.random()
    dyn = np.column_stack(
        [
            0.25 * np.sin(2 * np.pi * f * t) + 0.08 * np.sin(4 * np.pi * f * t + rng.random()),
            0.15 * np.sin(2 * np.pi * f * t + 1.0),
            0.08 * np.sin(np.pi * f * t + 0.3),
        ]
    )
    ang = np.radians(tilt_deg) * np.sin(2 * np.pi * 0.1 * t)  # slow orientation change
    g = np.column_stack([np.cos(ang), np.sin(ang), np.zeros(n)])
    return dyn + g + 0.01 * rng.standard_normal((n, 3))


def _rotation(seed: int) -> np.ndarray:
    q, r = np.linalg.qr(np.random.default_rng(seed).standard_normal((3, 3)))
    return q * np.sign(np.diag(r))


def _close(a: dict, b: dict, rtol: float = 1e-8) -> bool:
    return all(np.isclose(a[k], b[k], rtol=rtol, atol=1e-10) or (np.isnan(a[k]) and np.isnan(b[k])) for k in a)


# ---------------------------------------------------------------- presets


def test_primary_is_raw_zero_phase_10hz_pca():
    w = _active(0)
    primary = SwayFeatureExtractor.primary()
    ref = SwayFeatureExtractor.variant(PCAPlaneProjector(), ZeroPhaseButterworthLowPass(cutoff_hz=10.0))
    assert primary.config.prefilter is None
    assert primary.extract(w, FS).to_dict() == ref.extract(w, FS).to_dict()


@pytest.mark.parametrize("preset", ["posturography", "primary", "posture_removed"])
def test_presets_are_rotation_invariant(preset):
    ext = getattr(SwayFeatureExtractor, preset)()
    w = _active(1, tilt_deg=20.0)
    base = ext.extract(w, FS).to_dict()
    for seed in range(5):
        rotated = w @ _rotation(seed).T
        assert _close(ext.extract(rotated, FS).to_dict(), base, rtol=1e-6)


def test_posture_removal_takes_slow_tilt_out_of_the_spectrum():
    still, tilted = _active(2, tilt_deg=0.0), _active(2, tilt_deg=30.0)
    raw, ext = SwayFeatureExtractor.primary(), SwayFeatureExtractor.posture_removed()
    shift_raw = abs(raw.extract(tilted, FS).f50 - raw.extract(still, FS).f50)
    shift = abs(ext.extract(tilted, FS).f50 - ext.extract(still, FS).f50)
    assert shift < 0.1 * shift_raw


@pytest.mark.parametrize("preset", ["posturography", "primary", "posture_removed", "gravity_horizontal"])
def test_flipping_an_eigenvector_sign_changes_nothing(preset):
    w = _active(3)
    cfg = getattr(SwayFeatureExtractor, preset)().config
    flipped = SwayFeatureExtractor(replace(cfg, projector=FlippedPlaneProjector(cfg.projector)))
    assert _close(flipped.extract(w, FS).to_dict(), SwayFeatureExtractor(cfg).extract(w, FS).to_dict(), rtol=1e-9)


# ---------------------------------------------------------------- baselines


def test_baselines_are_rotation_invariant_and_complete():
    ext = BaselineExtractor()
    w = _active(4, tilt_deg=10.0)
    base = ext.extract(w, FS)
    assert tuple(base) == BASELINE_FEATURE_NAMES and all(np.isfinite(v) for v in base.values())
    for seed in range(5):
        assert _close(ext.extract(w @ _rotation(seed).T, FS), base, rtol=1e-6)


def test_baselines_gravity_frame_needs_gravity():
    w = _active(5)
    out = BaselineExtractor().extract(w - w.mean(axis=0), FS)  # mean removed
    assert np.isnan(out["GF_RMS_V"]) and np.isfinite(out["S3D_F50"])
