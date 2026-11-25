"""The catalogue of DADA's per-window features: definition, unit, family, invariance, references.

This module is the single source of the feature names. ``FEATURE_NAMES`` (the 17 metrics of
``SwayFeatures.to_dict()``) and ``COMPACT_FEATURE_NAMES`` (the 8 of ``SwayFeatures.compact()``) are
derived from ``FEATURES``, and so are the values those methods return.

Every feature is computed on acceleration (in g), not on a displacement trajectory. Unless stated
otherwise, "the plane signal" is the window projected onto the analysis plane and then low-pass
filtered, with in-plane axes x (first) and z (second) and duration T.
"""

from __future__ import annotations

import difflib
import operator
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

import numpy as np

from dada.errors import ConfigError, ConfigIssue

if TYPE_CHECKING:
    from dada.extractor import SwayFeatures


class Family(StrEnum):
    """What a feature describes."""

    AMPLITUDE = "amplitude"  # how much the plane signal varies (g, g^2 or g/s)
    FREQUENCY = "frequency"  # how fast it varies (Hz), or how its spectrum is spread
    SHAPE = "shape"  # the shape of its distribution in the plane (dimensionless)
    COVARIANCE = "covariance"  # the 3-D covariance of the window before the in-plane filter


class Invariance(StrEnum):
    """Which changes of the sensor's orientation leave a feature unchanged."""

    ROTATION_3D = "rotation_3d"
    """Any rotation or reflection of the sensor: the feature depends only on the eigenvalues of the
    window's 3-D covariance."""

    PLANE = "plane"
    """Any rotation or reflection within the analysis plane: the feature depends only on the plane.
    With a plane derived from the data (PCA or gravity-horizontal) it is therefore unchanged by any
    rotation or reflection of the sensor, provided the plane is defined (for the PCA plane, the
    second and third eigenvalues differ)."""

    AXIS_SIGN = "axis_sign"
    """The signs of the in-plane axes, but not their direction: the feature depends on the in-plane
    axes. It is unchanged by sensor rotation only when the window's two in-plane eigenvalues differ,
    so that the axes are defined."""


@dataclass(frozen=True)
class Reference:
    """A source whose definition a feature follows."""

    citation: str
    link: str


REFERENCES: Mapping[str, Reference] = MappingProxyType(
    {
        "prieto1996": Reference(
            "Prieto TE, Myklebust JB, Hoffmann RG, Lovett EG, Myklebust BM (1996). Measures of postural "
            "steadiness: differences between healthy young and elderly adults. IEEE Trans Biomed Eng "
            "43(9):956-966.",
            "https://doi.org/10.1109/10.532130",
        ),
        "huang2019": Reference(
            "Huang K, Ofek E, Gilad-Bachrach R (2019). Measuring sway with markerless depth camera. "
            "Microsoft Research Technical Report MSR-TR-2019-22; reference implementation GaitAndBalanceApp.",
            "https://github.com/microsoft/GaitAndBalanceApp",
        ),
    }
)


@dataclass(frozen=True)
class FeatureSpec:
    """One per-window feature.

    Attributes:
        name: The feature's name, the stem of its person-level columns.
        group: ``"primary"`` for the 17 metrics of ``SwayFeatures.to_dict()``; ``"derived"`` for those
            computed from them (``PathRate``, ``Anisotropy``, ``OutOfPlaneShare``).
        compact: Whether it is one of the 8 non-redundant features of ``SwayFeatures.compact()``.
        definition: One line, in plain text.
        unit: ``"g"``, ``"g^2"``, ``"g/s"``, ``"Hz"`` or ``"1"`` (dimensionless).
        family: What it describes.
        invariance: Which orientation changes leave it unchanged.
        references: Keys of ``REFERENCES`` whose definitions it follows; empty when defined by DADA.
        compute: Its value from a ``SwayFeatures``.
    """

    name: str
    group: Literal["primary", "derived"]
    compact: bool
    definition: str
    unit: str
    family: Family
    invariance: Invariance
    references: tuple[str, ...]
    compute: Callable[[SwayFeatures], float]


def _path_rate(f: SwayFeatures) -> float:
    return f.path / f.window_seconds if f.window_seconds > 0 else np.nan


def _anisotropy(f: SwayFeatures) -> float:
    return f.range_b / f.range_a if f.range_a > 0 else np.nan


def _out_of_plane_share(f: SwayFeatures) -> float:
    total = f.explained_var_pc1 + f.explained_var_pc2 + f.explained_var_pc3
    return f.explained_var_pc3 / total if total > 0 else np.nan


_P: Literal["primary"] = "primary"
_D: Literal["derived"] = "derived"
_A, _F, _S, _C = Family.AMPLITUDE, Family.FREQUENCY, Family.SHAPE, Family.COVARIANCE
_R3, _PL, _AX = Invariance.ROTATION_3D, Invariance.PLANE, Invariance.AXIS_SIGN
_ELLIPSE = "the 95% confidence ellipse of the plane signal (semi-axes 2.4477 sqrt(lambda) of its 2x2 covariance)"
_G = "of G(f), the sum of the two in-plane Hamming-windowed periodograms, over the bins f >= the low cutoff"


def _spec(
    name: str,
    group: Literal["primary", "derived"],
    compact: bool,
    definition: str,
    unit: str,
    family: Family,
    invariance: Invariance,
    references: tuple[str, ...],
    compute: Callable[[SwayFeatures], float] | str,
) -> FeatureSpec:
    if isinstance(compute, str):
        compute = operator.attrgetter(compute)
    return FeatureSpec(name, group, compact, definition, unit, family, invariance, references, compute)


FEATURES: Mapping[str, FeatureSpec] = MappingProxyType(
    {
        f.name: f
        for f in (
            _spec("MedianX_MAD", _P, False, "median absolute deviation of x from its median", "g", _A, _AX,
                  ("huang2019",), "median_x_mad"),
            _spec("MedianZ_MAD", _P, False, "median absolute deviation of z from its median", "g", _A, _AX,
                  ("huang2019",), "median_z_mad"),
            _spec("MedianDistance", _P, False,
                  "median distance of the plane samples from their coordinate-wise median point", "g", _A, _AX,
                  ("huang2019",), "median_distance"),
            _spec("RMS", _P, True, "root-mean-square distance of the plane samples from their mean", "g", _A, _PL,
                  ("prieto1996", "huang2019"), "rms"),
            _spec("Path", _P, False, "length of the plane trajectory, sum of |a(t+1) - a(t)|", "g", _A, _PL,
                  ("prieto1996", "huang2019"), "path"),
            _spec("Area", _P, False, f"area of {_ELLIPSE}", "g^2", _A, _PL, ("prieto1996", "huang2019"), "area"),
            _spec("RangeA", _P, False, f"major axis of {_ELLIPSE}", "g", _A, _PL, ("huang2019",), "range_a"),
            _spec("RangeB", _P, False, f"minor axis of {_ELLIPSE}", "g", _A, _PL, ("huang2019",), "range_b"),
            _spec("MedianFrequency", _P, False,
                  "Path / (T x (pi/2) sqrt(2a^2 + 2b^2)), with a, b the ellipse semi-axes; a time-domain ratio, "
                  "not the median of the spectrum", "Hz", _F, _PL, ("huang2019",), "median_frequency"),
            _spec("PWR", _P, False, f"power, sum of G(f) df, {_G}", "g^2", _A, _PL,
                  ("prieto1996", "huang2019"), "pwr"),
            _spec("F50", _P, True, f"lowest frequency below which 50% of the power lies, {_G}", "Hz", _F, _PL,
                  ("prieto1996", "huang2019"), "f50"),
            _spec("F95", _P, True, f"lowest frequency below which 95% of the power lies, {_G}", "Hz", _F, _PL,
                  ("prieto1996", "huang2019"), "f95"),
            _spec("CentroidFrequency", _P, True, f"sqrt(u2 / u0), with u_k the sum of f^k G(f), {_G}", "Hz", _F, _PL,
                  ("prieto1996", "huang2019"), "centroid_frequency"),
            _spec("FrequencyDispersion", _P, True, f"sqrt(1 - u1^2 / (u0 u2)), with u_k the sum of f^k G(f), {_G}",
                  "1", _F, _PL, ("prieto1996", "huang2019"), "frequency_dispersion"),
            _spec("ExplainedVar_PC1", _P, False,
                  "largest eigenvalue of the 3x3 covariance of the window given to the projector", "g^2", _C, _R3,
                  (), "explained_var_pc1"),
            _spec("ExplainedVar_PC2", _P, False,
                  "second eigenvalue of the 3x3 covariance of the window given to the projector", "g^2", _C, _R3,
                  (), "explained_var_pc2"),
            _spec("ExplainedVar_PC3", _P, False,
                  "smallest eigenvalue of the 3x3 covariance of the window given to the projector", "g^2", _C, _R3,
                  (), "explained_var_pc3"),
            _spec("PathRate", _D, True, "Path / T, the mean rate of change of the plane signal", "g/s", _A, _PL,
                  (), _path_rate),
            _spec("Anisotropy", _D, True, "RangeB / RangeA, in [0, 1]", "1", _S, _PL, (), _anisotropy),
            _spec("OutOfPlaneShare", _D, True,
                  "ExplainedVar_PC3 / (ExplainedVar_PC1 + ExplainedVar_PC2 + ExplainedVar_PC3), in [0, 1/3]", "1",
                  _C, _R3, (), _out_of_plane_share),
        )
    }
)  # fmt: skip

#: The 17 per-window metrics, in output order: the stems of the person-level column names.
FEATURE_NAMES: tuple[str, ...] = tuple(n for n, f in FEATURES.items() if f.group == "primary")

#: The 8 features that are not algebraically derivable from one another. Dropped, with the identity
#: that makes each derivable (per window):
#:
#: - RangeA, RangeB, Area from RMS and Anisotropy (RMS^2 = (N-1)/N (lambda1 + lambda2));
#: - PWR, approximately RMS^2 (Parseval, above the low-frequency cutoff);
#: - MedianFrequency, approximately PathRate / RMS;
#: - MedianDistance and the MADs, robust variants of RMS (the MADs are also not in-plane invariant);
#: - ExplainedVar_PC1..3, from RMS (the in-plane share) and OutOfPlaneShare.
COMPACT_FEATURE_NAMES: tuple[str, ...] = (
    "RMS",
    "PathRate",
    "Anisotropy",
    "OutOfPlaneShare",
    "F50",
    "F95",
    "CentroidFrequency",
    "FrequencyDispersion",
)


def feature_names(selection: Literal["all", "compact"] | Sequence[str] = "all") -> tuple[str, ...]:
    """The names a feature selection stands for.

    Args:
        selection: ``"all"`` (the 17 metrics), ``"compact"`` (the 8 non-redundant ones), or a list of
            names from ``FEATURES``, which may include the derived ones.

    Raises:
        ConfigError: for an unknown name, with the closest match, or a repeated one.
    """
    if selection == "all":
        return FEATURE_NAMES
    if selection == "compact":
        return COMPACT_FEATURE_NAMES
    if isinstance(selection, str):
        raise ConfigError([ConfigIssue("", f"unknown feature selection {selection!r}", ("all", "compact"))])
    issues = []
    for name in selection:
        if name not in FEATURES:
            close = difflib.get_close_matches(str(name), list(FEATURES), n=1)
            issues.append(ConfigIssue("", f"unknown feature {name!r}", (), close[0] if close else None))
    repeated = sorted({n for n in selection if list(selection).count(n) > 1})
    if repeated:
        issues.append(ConfigIssue("", f"features listed more than once: {', '.join(repeated)}"))
    if issues:
        raise ConfigError(issues)
    return tuple(selection)


def feature_values(features: SwayFeatures, names: Sequence[str]) -> dict[str, float]:
    """The values of the named features of one window."""
    return {name: FEATURES[name].compute(features) for name in names}
