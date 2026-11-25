"""The feature catalogue: names, units, invariance claims, and the values it computes."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from dada import COMPACT_FEATURE_NAMES, FEATURE_NAMES, ConfigError, SwayFeatureExtractor
from dada.catalogue import FEATURES, REFERENCES, Invariance, feature_names
from dada.components import FlippedPlaneProjector, PlaneProjection, PlaneProjector

FS = 30.0
PRESETS = ("posturography", "primary", "posture_removed", "gravity_horizontal")

V11_FEATURE_NAMES = (
    "MedianX_MAD", "MedianZ_MAD", "MedianDistance", "RMS", "Path", "Area", "RangeA", "RangeB",
    "MedianFrequency", "PWR", "F50", "F95", "CentroidFrequency", "FrequencyDispersion",
    "ExplainedVar_PC1", "ExplainedVar_PC2", "ExplainedVar_PC3",
)  # fmt: skip
V11_COMPACT_NAMES = (
    "RMS", "PathRate", "Anisotropy", "OutOfPlaneShare", "F50", "F95", "CentroidFrequency", "FrequencyDispersion",
)  # fmt: skip


def _window(seed: int = 0, n: int = 900) -> np.ndarray:
    """A skewed, anisotropic (N, 3) window with gravity, so medians differ from means."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / FS
    dyn = np.column_stack(
        [
            0.05 * np.sin(2 * np.pi * 1.8 * t) + 0.02 * rng.exponential(1.0, n),
            0.02 * np.sin(2 * np.pi * 0.9 * t + 0.4) + 0.01 * rng.standard_normal(n),
            0.004 * rng.standard_normal(n),
        ]
    )
    return dyn + np.array([0.1, 0.2, 0.97])


def _all_features(extractor: SwayFeatureExtractor, window: np.ndarray) -> dict[str, float]:
    f = extractor.extract(window, fs=FS)
    return {**f.to_dict(), **f.compact()}


class _RotatedPlane(PlaneProjector):
    """Rotate the plane coordinates of another projector by ``theta`` (an in-plane rotation)."""

    def __init__(self, base: PlaneProjector, theta: float) -> None:
        self.base, self.theta = base, theta

    def project(self, window: np.ndarray) -> PlaneProjection:
        p = self.base.project(window)
        c, s = np.cos(self.theta), np.sin(self.theta)
        return PlaneProjection(x=c * p.x - s * p.z, z=s * p.x + c * p.z, eigenvalues=p.eigenvalues)


def test_names_are_the_v11_names():
    assert FEATURE_NAMES == V11_FEATURE_NAMES
    assert COMPACT_FEATURE_NAMES == V11_COMPACT_NAMES
    assert set(COMPACT_FEATURE_NAMES) == {n for n, f in FEATURES.items() if f.compact}
    assert list(FEATURES) == [*V11_FEATURE_NAMES, "PathRate", "Anisotropy", "OutOfPlaneShare"]


def test_every_feature_is_documented():
    for name, f in FEATURES.items():
        assert f.name == name and f.definition and f.unit in {"g", "g^2", "g/s", "Hz", "1"}, name
        assert set(f.references) <= set(REFERENCES), name
        assert f.group == ("primary" if name in FEATURE_NAMES else "derived"), name


def test_compact_values_are_the_v11_formulas():
    f = SwayFeatureExtractor().extract(_window(1), fs=FS)
    total = f.explained_var_pc1 + f.explained_var_pc2 + f.explained_var_pc3
    expected = {
        "RMS": f.rms,
        "PathRate": f.path / f.window_seconds,
        "Anisotropy": f.range_b / f.range_a,
        "OutOfPlaneShare": f.explained_var_pc3 / total,
        "F50": f.f50,
        "F95": f.f95,
        "CentroidFrequency": f.centroid_frequency,
        "FrequencyDispersion": f.frequency_dispersion,
    }
    assert f.compact() == expected
    assert list(f.to_dict().values())[3] == f.rms


@pytest.mark.parametrize("preset", PRESETS)
def test_invariance_claims_hold(preset):
    """Each feature is unchanged exactly by the orientation changes the catalogue claims."""
    ext = getattr(SwayFeatureExtractor, preset)()
    window = _window(2)
    ref = _all_features(ext, window)
    flipped = _all_features(
        SwayFeatureExtractor(replace(ext.config, projector=FlippedPlaneProjector(ext.config.projector))), window
    )
    rotated = _all_features(
        SwayFeatureExtractor(replace(ext.config, projector=_RotatedPlane(ext.config.projector, 0.7))), window
    )
    for name, f in FEATURES.items():
        np.testing.assert_allclose(flipped[name], ref[name], rtol=1e-9, err_msg=f"{name}: axis sign")
        if f.invariance in (Invariance.PLANE, Invariance.ROTATION_3D):
            np.testing.assert_allclose(rotated[name], ref[name], rtol=1e-9, err_msg=f"{name}: in-plane rotation")
        else:  # AXIS_SIGN: the claim is tight, an in-plane rotation does change the value
            assert abs(rotated[name] - ref[name]) > 1e-6 * abs(ref[name]), name


@pytest.mark.parametrize("preset", PRESETS)
def test_units_scale_with_the_acceleration(preset):
    """Multiplying the acceleration by k scales g by k, g^2 by k^2, g/s by k; Hz and 1 are unchanged."""
    ext = getattr(SwayFeatureExtractor, preset)()
    window, k = _window(3), 3.0
    ref = _all_features(ext, window)
    scaled = _all_features(ext, k * window)
    power = {"g": 1, "g/s": 1, "g^2": 2, "Hz": 0, "1": 0}
    for name, f in FEATURES.items():
        np.testing.assert_allclose(scaled[name], ref[name] * k ** power[f.unit], rtol=1e-9, err_msg=name)


def test_feature_selection():
    assert feature_names("all") == FEATURE_NAMES
    assert feature_names("compact") == COMPACT_FEATURE_NAMES
    assert feature_names(["RMS", "PathRate"]) == ("RMS", "PathRate")
    with pytest.raises(ConfigError) as caught:
        feature_names(["RMS", "Centroid_Frequency", "RMS"])
    messages = [str(i) for i in caught.value.issues]
    assert "Did you mean CentroidFrequency?" in messages[0] and "more than once: RMS" in messages[1]
    with pytest.raises(ConfigError, match="Allowed: all, compact"):
        feature_names("everything")
