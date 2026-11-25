"""Per-window DADA feature extraction: raw triaxial window -> 17 metrics.

Presets (all share the orientation-invariant spectrum and the published spectral statistics):

- ``SwayFeatureExtractor.posturography()`` (the default, ``SwayFeatureExtractor()``): PCA plane,
  causal 4th-order Butterworth low-pass at 3.5 Hz, the posturography convention (Mancini et al.
  2012; Huang et al. 2019).
- ``SwayFeatureExtractor.primary()``: PCA plane, zero-phase 10 Hz low-pass. It keeps the gait
  harmonics that 3.5 Hz removes, and lets more sensor noise through.
- ``SwayFeatureExtractor.posture_removed()``: ``primary`` with a zero-phase 0.3 Hz high-pass on
  each raw axis, which removes slow orientation change before the plane is fitted.
- ``SwayFeatureExtractor.gravity_horizontal()``: the gravity-aligned horizontal plane of
  accelerometer posturography, zero-phase 3.5 Hz low-pass.
- ``SwayFeatureExtractor.variant(projector, signal_filter, prefilter=None)``: any other
  combination, e.g. for a plane x cutoff ablation.
- ``extractor.with_prefilter(prefilter)``: the same pipeline with an input stage applied to each
  raw axis.

``SwayFeatures.compact()`` reduces the 17 metrics to 8 that are not algebraically derivable
from one another (see ``COMPACT_FEATURE_NAMES``).

All quantities are computed on acceleration (g), not on a displacement trajectory. The
time-domain names (path, area, range) come from posturography, where the same formulas are
applied to centre-of-pressure displacement. A window whose samples are identical on all three
axes (no recorded signal) has no defined plane or spectrum and returns NaN for every metric.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace

import numpy as np

from dada.components import (
    ButterworthLowPass,
    GravityHorizontalProjector,
    PCAPlaneProjector,
    PlaneProjector,
    PublishedSpectralStatistics,
    SignalFilter,
    SpectralStatistics,
    SpectrumEstimator,
    SummedAxisSpectrum,
    ZeroPhaseButterworthHighPass,
    ZeroPhaseButterworthLowPass,
)

POSTUROGRAPHY_CUTOFF_HZ = 3.5  # standing-sway low-pass (Mancini et al. 2012; Huang et al. 2019)
PRIMARY_CUTOFF_HZ = 10.0  # keeps gait harmonics at 30 Hz sampling
POSTURE_HIGHPASS_HZ = 0.3

# Scale of the 95% confidence ellipse: sqrt(chi2_2(0.95)) = 2.4477 (Huang et al. 2019).
ELLIPSE_SCALE_95 = 2.4477

# Output keys, in order; these are the stems of the person-level column names (``dada.aggregate``).
FEATURE_NAMES: tuple[str, ...] = (
    "MedianX_MAD",
    "MedianZ_MAD",
    "MedianDistance",
    "RMS",
    "Path",
    "Area",
    "RangeA",
    "RangeB",
    "MedianFrequency",
    "PWR",
    "F50",
    "F95",
    "CentroidFrequency",
    "FrequencyDispersion",
    "ExplainedVar_PC1",
    "ExplainedVar_PC2",
    "ExplainedVar_PC3",
)

# Non-redundant subset. Dropped, with the identity that makes each derivable (per window):
#   RangeA, RangeB, Area      <- RMS and Anisotropy  (RMS^2 = (N-1)/N (lambda1 + lambda2))
#   PWR                       ~= RMS^2               (Parseval, above the low-frequency cutoff)
#   MedianFrequency           ~ PathRate / RMS
#   MedianDistance, MAD X/Z   robust variants of RMS; MAD X/Z also not in-plane invariant
#   ExplainedVar_PC1..3       -> RMS (in-plane share) and OutOfPlaneShare
COMPACT_FEATURE_NAMES: tuple[str, ...] = (
    "RMS",  # amplitude, g
    "PathRate",  # Path / T: mean rate of change of planar acceleration, g/s
    "Anisotropy",  # RangeB / RangeA = sqrt(lambda2 / lambda1) of the filtered plane, in [0, 1]
    "OutOfPlaneShare",  # lambda3 / (lambda1 + lambda2 + lambda3) of the raw window, in [0, 1/3]
    "F50",
    "F95",
    "CentroidFrequency",
    "FrequencyDispersion",
)


@dataclass(frozen=True)
class SwayFeatures:
    """The 17 per-window metrics (units in the comments). ``to_dict`` uses ``FEATURE_NAMES``.

    ``median_frequency`` is the path / (duration x ellipse "circumference") ratio of Huang et al.
    (2019), not the median of the spectrum. ``explained_var_pc1..3`` are the eigenvalues (g^2) of
    the covariance of the unfiltered window, not variance ratios.
    """

    median_x_mad: float
    median_z_mad: float
    median_distance: float
    rms: float
    path: float
    area: float
    range_a: float
    range_b: float
    median_frequency: float
    pwr: float
    f50: float
    f95: float
    centroid_frequency: float
    frequency_dispersion: float
    explained_var_pc1: float
    explained_var_pc2: float
    explained_var_pc3: float
    window_seconds: float = np.nan

    @classmethod
    def empty(cls, window_seconds: float = np.nan) -> SwayFeatures:
        """All-NaN metrics, for a window without a defined plane or spectrum."""
        metrics = {f.name: np.nan for f in fields(cls) if f.name != "window_seconds"}
        return cls(**metrics, window_seconds=window_seconds)

    def to_dict(self) -> dict[str, float]:
        """Return the 17 metrics keyed by ``FEATURE_NAMES``."""
        metric_fields = [f.name for f in fields(self)][: len(FEATURE_NAMES)]
        return {name: getattr(self, f) for name, f in zip(FEATURE_NAMES, metric_fields, strict=True)}

    def compact(self) -> dict[str, float]:
        """Return the 8 non-redundant metrics keyed by ``COMPACT_FEATURE_NAMES``."""
        total = self.explained_var_pc1 + self.explained_var_pc2 + self.explained_var_pc3
        return {
            "RMS": self.rms,
            "PathRate": self.path / self.window_seconds if self.window_seconds > 0 else np.nan,
            "Anisotropy": self.range_b / self.range_a if self.range_a > 0 else np.nan,
            "OutOfPlaneShare": self.explained_var_pc3 / total if total > 0 else np.nan,
            "F50": self.f50,
            "F95": self.f95,
            "CentroidFrequency": self.centroid_frequency,
            "FrequencyDispersion": self.frequency_dispersion,
        }


@dataclass(frozen=True)
class ExtractorConfig:
    """Pipeline composition; usually built via the ``SwayFeatureExtractor`` presets.

    ``low_freq_cutoff_hz`` drops spectral bins below it before the spectral metrics are computed.
    """

    projector: PlaneProjector
    signal_filter: SignalFilter
    spectrum: SpectrumEstimator
    spectral_stats: SpectralStatistics
    low_freq_cutoff_hz: float = 0.05
    prefilter: SignalFilter | None = None  # applied to each raw axis before projection


class SwayFeatureExtractor:
    """Compute the 17 DADA metrics for one window of raw triaxial acceleration."""

    def __init__(self, config: ExtractorConfig | None = None) -> None:
        self.config: ExtractorConfig = config if config is not None else self.posturography().config

    @classmethod
    def posturography(cls, cutoff_hz: float = POSTUROGRAPHY_CUTOFF_HZ) -> SwayFeatureExtractor:
        """The default: PCA plane, causal 4th-order Butterworth low-pass at 3.5 Hz."""
        return cls(
            ExtractorConfig(
                projector=PCAPlaneProjector(canonical_signs=True),
                signal_filter=ButterworthLowPass(order=4, cutoff_hz=cutoff_hz),
                spectrum=SummedAxisSpectrum(),
                spectral_stats=PublishedSpectralStatistics(),
            )
        )

    @classmethod
    def variant(
        cls, projector: PlaneProjector, signal_filter: SignalFilter, prefilter: SignalFilter | None = None
    ) -> SwayFeatureExtractor:
        """Any plane/filter combination with the invariant spectrum and published statistics."""
        return cls(
            ExtractorConfig(
                projector=projector,
                signal_filter=signal_filter,
                spectrum=SummedAxisSpectrum(),
                spectral_stats=PublishedSpectralStatistics(),
                prefilter=prefilter,
            )
        )

    @classmethod
    def primary(cls, cutoff_hz: float = PRIMARY_CUTOFF_HZ) -> SwayFeatureExtractor:
        """PCA plane with a zero-phase low-pass (default 10 Hz) on raw input."""
        return cls.variant(PCAPlaneProjector(), ZeroPhaseButterworthLowPass(order=4, cutoff_hz=cutoff_hz))

    @classmethod
    def posture_removed(
        cls, highpass_hz: float = POSTURE_HIGHPASS_HZ, cutoff_hz: float = PRIMARY_CUTOFF_HZ
    ) -> SwayFeatureExtractor:
        """``primary`` with a zero-phase high-pass on each raw axis (removes slow orientation change)."""
        return cls.variant(
            PCAPlaneProjector(),
            ZeroPhaseButterworthLowPass(order=4, cutoff_hz=cutoff_hz),
            prefilter=ZeroPhaseButterworthHighPass(order=4, cutoff_hz=highpass_hz),
        )

    @classmethod
    def gravity_horizontal(cls, cutoff_hz: float = POSTUROGRAPHY_CUTOFF_HZ) -> SwayFeatureExtractor:
        """Gravity-aligned horizontal plane with a zero-phase low-pass (default 3.5 Hz)."""
        return cls.variant(GravityHorizontalProjector(), ZeroPhaseButterworthLowPass(order=4, cutoff_hz=cutoff_hz))

    def with_prefilter(self, prefilter: SignalFilter | None) -> SwayFeatureExtractor:
        """The same pipeline with ``prefilter`` as its input stage (``None``: raw input)."""
        return SwayFeatureExtractor(replace(self.config, prefilter=prefilter))

    def extract(self, window: np.ndarray, fs: float = 30.0) -> SwayFeatures:
        """Extract the metrics from a (3, N) or (N, 3) window sampled at ``fs`` Hz.

        A window whose samples are identical on all three axes returns NaN for every metric. The
        test compares the samples themselves, not a variance, because round-off gives a constant
        window a tiny nonzero variance and therefore a meaningless spectrum.
        """
        cfg = self.config
        w = _as_samples_by_axes(window)
        if w.shape[0] == 0 or bool(np.all(w == w[0])):
            return SwayFeatures.empty(w.shape[0] / fs)
        window = w
        if cfg.prefilter is not None:
            window = np.column_stack([cfg.prefilter.apply(w[:, k], fs) for k in range(3)])
        plane = cfg.projector.project(window)
        x = cfg.signal_filter.apply(plane.x, fs)
        z = cfg.signal_filter.apply(plane.z, fs)

        a, b, area, perimeter = _confidence_ellipse(x, z)
        path = _path_length(x, z)
        duration = x.size / fs
        mx, mz = float(np.median(x)), float(np.median(z))
        cx, cz = float(np.mean(x)), float(np.mean(z))

        spectrum = cfg.spectrum.estimate(x, z, fs).above(cfg.low_freq_cutoff_hz)
        stats = cfg.spectral_stats
        ev = plane.eigenvalues
        return SwayFeatures(
            median_x_mad=float(np.median(np.abs(x - mx))),
            median_z_mad=float(np.median(np.abs(z - mz))),
            median_distance=float(np.median(np.hypot(x - mx, z - mz))),
            rms=float(np.sqrt(np.mean((x - cx) ** 2 + (z - cz) ** 2))),
            path=path,
            area=area,
            range_a=2.0 * a,
            range_b=2.0 * b,
            median_frequency=path / (duration * perimeter) if duration > 0 and perimeter > 0 else np.nan,
            pwr=stats.power(spectrum),
            f50=stats.quantile_frequency(spectrum, 0.5),
            f95=stats.quantile_frequency(spectrum, 0.95),
            centroid_frequency=stats.centroid(spectrum),
            frequency_dispersion=stats.dispersion(spectrum),
            explained_var_pc1=float(ev[0]),
            explained_var_pc2=float(ev[1]),
            explained_var_pc3=float(ev[2]),
            window_seconds=duration,
        )


def _as_samples_by_axes(window: np.ndarray) -> np.ndarray:
    """Return the window as a float (N, 3) array in axis-major (Fortran) memory order.

    (3, N) input is transposed. The fixed memory order makes every metric independent of how the
    caller laid out the window: NumPy sums in a different order for a C-ordered and a Fortran-ordered
    array, which changes the last bits of a covariance or a projection. It is the order of a
    window cut from a recording loaded by ``ActiGraphCsvLoader``, so those results are unchanged.
    """
    w = np.asarray(window, float)
    if w.ndim != 2 or 3 not in w.shape:
        raise ValueError(f"expected a (N, 3) or (3, N) window, got shape {w.shape}")
    return np.asfortranarray(w.T if w.shape[0] == 3 else w)


def _path_length(x: np.ndarray, z: np.ndarray) -> float:
    return float(np.sum(np.hypot(np.diff(x), np.diff(z))))


def _confidence_ellipse(x: np.ndarray, z: np.ndarray) -> tuple[float, float, float, float]:
    """Semi-axes, area and "circumference" of the 95% ellipse, as defined by Huang et al. (2019).

    The circumference term (pi/2) sqrt(2a^2 + 2b^2) is half the usual RMS approximation of an
    ellipse perimeter (pi sqrt(2a^2 + 2b^2)). It is kept as published; it only rescales the median
    frequency by a constant factor.
    """
    if x.size < 2:
        return np.nan, np.nan, np.nan, np.nan
    eig = np.linalg.eigvalsh(np.cov(np.vstack([x, z])))
    a = ELLIPSE_SCALE_95 * np.sqrt(max(float(np.max(eig)), 0.0))
    b = ELLIPSE_SCALE_95 * np.sqrt(max(float(np.min(eig)), 0.0))
    return float(a), float(b), float(np.pi * a * b), float(np.pi / 2.0 * np.sqrt(2 * a * a + 2 * b * b))
