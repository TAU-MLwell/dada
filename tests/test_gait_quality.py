from __future__ import annotations

import numpy as np
import pytest

from dada.gait_quality import GAIT_QUALITY_NAMES, GaitQualityExtractor

FS = 30.0


def _walk(cadence_spm: float = 110.0, seconds: float = 10.0, asym: float = 0.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * FS)) / FS
    f_step = cadence_spm / 60.0
    v = 0.3 * np.sin(2 * np.pi * f_step * t) + asym * np.sin(np.pi * f_step * t)  # asym adds a stride component
    ap = 0.2 * np.sin(2 * np.pi * f_step * t + 0.5)
    ml = 0.1 * np.sin(np.pi * f_step * t)
    w = np.column_stack([v, ap, ml]) + 0.01 * rng.standard_normal((t.size, 3))
    w[:, 0] += 1.0
    return w


def test_cadence_recovered():
    g = GaitQualityExtractor().extract(_walk(110.0), FS)
    assert g.cadence == pytest.approx(110.0, rel=0.06)


def test_symmetric_gait_more_regular_and_harmonic_than_asymmetric():
    ext = GaitQualityExtractor()
    sym, asym = ext.extract(_walk(asym=0.0), FS), ext.extract(_walk(asym=0.15), FS)
    assert sym.step_regularity > asym.step_regularity
    assert sym.harmonic_ratio_v > asym.harmonic_ratio_v


def test_invariant_to_sensor_orientation():
    w = _walk(seed=3)
    q, _ = np.linalg.qr(np.random.default_rng(4).standard_normal((3, 3)))
    ext = GaitQualityExtractor()
    a, b = ext.extract(w, FS).to_dict(), ext.extract(w @ q.T, FS).to_dict()
    for k in GAIT_QUALITY_NAMES:
        assert a[k] == pytest.approx(b[k], rel=1e-6, abs=1e-9), k
