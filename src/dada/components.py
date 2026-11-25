"""Pluggable stages of the DADA per-window pipeline.

Each stage is an abstract base class with interchangeable implementations: the plane projection
(``PlaneProjector``), the per-axis filter (``SignalFilter``), the spectrum estimate
(``SpectrumEstimator``) and the spectral summary statistics (``SpectralStatistics``). A new variant
is a subclass passed through ``dada.extractor.ExtractorConfig``.
"""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass

import numpy as np
from scipy import signal

from dada.registry import Component, component, param, stage

# ---------------------------------------------------------------- projection


@dataclass(frozen=True)
class PlaneProjection:
    """A window projected onto its first two principal axes."""

    x: np.ndarray
    z: np.ndarray
    eigenvalues: np.ndarray  # all three, descending; covariance of the unfiltered window


@stage("projector", group="dada.projectors")
class PlaneProjector(Component):
    """Map a raw triaxial window to a 2-D plane."""

    @abstractmethod
    def project(self, window: np.ndarray) -> PlaneProjection:
        """Project a (3, N) or (N, 3) window."""


@component("pca")
@dataclass(eq=False)
class PCAPlaneProjector(PlaneProjector):
    """Per-window PCA on the centered signal.

    With ``canonical_signs=True`` (default) each eigenvector is flipped so that its
    largest-magnitude loading is positive, which makes the projected axes deterministic. With
    ``False`` the signs are whatever ``numpy.linalg.eigh`` returns. The metrics computed by
    ``SwayFeatureExtractor`` do not depend on the signs either way.
    """

    canonical_signs: bool = param(True, doc="flip each eigenvector so that its largest loading is positive")

    def project(self, window: np.ndarray) -> PlaneProjection:
        """See base class."""
        w = np.asarray(window, float)
        x = w.T if w.shape[0] == 3 else w
        xc = x - x.mean(axis=0, keepdims=True)
        eigvals, eigvecs = np.linalg.eigh(np.cov(xc, rowvar=False))
        order = np.argsort(eigvals)[::-1]
        eigvals, eigvecs = eigvals[order], eigvecs[:, order]
        if self.canonical_signs:
            eigvecs = _canonicalize(eigvecs)
        pc = xc @ eigvecs
        return PlaneProjection(x=pc[:, 0], z=pc[:, 1], eigenvalues=eigvals)


def _canonicalize(vecs: np.ndarray) -> np.ndarray:
    """Flip each column so that its largest-magnitude loading is positive."""
    pivot = vecs[np.argmax(np.abs(vecs), axis=0), np.arange(vecs.shape[1])]
    return vecs * np.where(pivot < 0, -1.0, 1.0)


@component("flipped")
@dataclass(eq=False)
class FlippedPlaneProjector(PlaneProjector):
    """Wrap a projector and negate the second in-plane axis.

    The flip is equivalent to an arbitrary eigenvector sign. An orientation-invariant pipeline
    returns the same metrics with and without it, so the wrapper is a ready-made invariance test
    on real windows.
    """

    base: PlaneProjector = param(doc="the projector whose second in-plane axis is negated")

    def project(self, window: np.ndarray) -> PlaneProjection:
        """See base class."""
        p = self.base.project(window)
        return PlaneProjection(x=p.x, z=-p.z, eigenvalues=p.eigenvalues)


@component("gravity_horizontal")
@dataclass(eq=False)
class GravityHorizontalProjector(PlaneProjector):
    """Horizontal plane orthogonal to gravity, with PCA axes within it (posturography frame).

    Accelerometer sway studies analyse the horizontal plane after aligning one axis with gravity
    (Moe-Nilssen 1998; Mancini et al. 2012; for free-living sway, Meyer et al. 2024,
    doi:10.1109/TNSRE.2024.3366903). Gravity is estimated per
    window as the mean of the *raw* (uncentered) signal, so the input must still contain the
    static gravity component, as ActiGraph raw data does. Within the horizontal plane the axes
    are the principal axes of the horizontal acceleration, since anterior-posterior and
    medio-lateral directions cannot be recovered from a single uncalibrated sensor. The
    projection is invariant to sensor orientation, like the PCA plane.

    ``eigenvalues`` are those of the full 3-D window covariance, as for ``PCAPlaneProjector``,
    so the eigenvalue features do not depend on the choice of plane.
    """

    requires = frozenset({"gravity"})

    min_gravity_g: float = param(0.5, doc="smallest window-mean acceleration accepted as gravity", unit="g", gt=0)

    def project(self, window: np.ndarray) -> PlaneProjection:
        """See base class."""
        w = np.asarray(window, float)
        x = w.T if w.shape[0] == 3 else w
        g = x.mean(axis=0)
        norm = float(np.linalg.norm(g))
        if norm < self.min_gravity_g:
            raise ValueError(
                f"window mean is {norm:.3f} g; GravityHorizontalProjector needs raw acceleration "
                "that still contains gravity"
            )
        u = g / norm
        xc = x - g
        cov = np.cov(xc, rowvar=False)
        proj = np.eye(3) - np.outer(u, u)
        h_vals, h_vecs = np.linalg.eigh(proj @ cov @ proj)
        h_vecs = _canonicalize(h_vecs[:, np.argsort(h_vals)[::-1][:2]])
        h = xc @ h_vecs
        eigvals = np.sort(np.linalg.eigvalsh(cov))[::-1]
        return PlaneProjection(x=h[:, 0], z=h[:, 1], eigenvalues=eigvals)


# ---------------------------------------------------------------- filtering


@stage("filter", group="dada.filters")
class SignalFilter(Component):
    """A filter applied independently to each in-plane axis."""

    @abstractmethod
    def apply(self, x: np.ndarray, fs: float) -> np.ndarray:
        """Filter one axis sampled at ``fs`` Hz."""


@component("identity")
@dataclass(eq=False)
class IdentityFilter(SignalFilter):
    """No filtering."""

    def apply(self, x: np.ndarray, fs: float) -> np.ndarray:
        """See base class."""
        return np.asarray(x, float)


@component("butterworth_lowpass")
@dataclass(eq=False)
class ButterworthLowPass(SignalFilter):
    """Causal Butterworth low-pass, started in steady state at the first sample.

    The defaults (order 4, 3.5 Hz) are the low-pass of the posturography literature (Mancini et
    al. 2012; Huang et al. 2019), as used by the ``posturography`` preset. The filter is designed
    at the recording's sampling rate.
    """

    order: int = param(4, doc="filter order", ge=1)
    cutoff_hz: float = param(3.5, doc="cutoff frequency (-3 dB)", unit="Hz", gt=0)

    def check_fs(self, fs: float) -> str | None:
        """See base class."""
        return _below_nyquist(self.cutoff_hz, fs)

    def apply(self, x: np.ndarray, fs: float) -> np.ndarray:
        """See base class."""
        x = np.asarray(x, float)
        if x.size == 0:
            return x
        b, a = signal.butter(self.order, self.cutoff_hz, fs=fs)
        y, _ = signal.lfilter(b, a, x, zi=signal.lfilter_zi(b, a) * x[0])
        return y


@component("butterworth_lowpass_zerophase")
@dataclass(eq=False)
class ZeroPhaseButterworthLowPass(SignalFilter):
    """Zero-phase (forward-backward) Butterworth low-pass (e.g. Mancini et al. 2012).

    Forward-backward filtering squares the magnitude response, so the -3 dB point of the
    combined filter lies below ``cutoff_hz`` (the design cutoff, which is -3 dB per pass).
    3.5 Hz is the standing-sway convention; on walking it truncates the gait harmonics, so the
    upper spectral metrics (F95, centroid) then partly describe the filter.
    """

    order: int = param(4, doc="filter order (of each pass)", ge=1)
    cutoff_hz: float = param(3.5, doc="design cutoff frequency (-3 dB per pass)", unit="Hz", gt=0)

    def check_fs(self, fs: float) -> str | None:
        """See base class."""
        return _below_nyquist(self.cutoff_hz, fs)

    def apply(self, x: np.ndarray, fs: float) -> np.ndarray:
        """See base class."""
        x = np.asarray(x, float)
        if x.size == 0:
            return x
        if not 0 < self.cutoff_hz < fs / 2:
            raise ValueError(f"cutoff {self.cutoff_hz} Hz must lie in (0, {fs / 2}) Hz at fs = {fs} Hz")
        sos = signal.butter(self.order, self.cutoff_hz, fs=fs, output="sos")
        return signal.sosfiltfilt(sos, x)


@component("butterworth_highpass_zerophase")
@dataclass(eq=False)
class ZeroPhaseButterworthHighPass(SignalFilter):
    """Zero-phase (forward-backward) Butterworth high-pass.

    Used as a pre-filter on all three raw axes (``ExtractorConfig.prefilter``) to remove slow
    orientation change before the plane is fitted (the ``posture_removed`` preset). The
    same linear filter applied to every axis commutes with rotations, so orientation invariance
    is preserved.
    """

    order: int = param(4, doc="filter order (of each pass)", ge=1)
    cutoff_hz: float = param(0.3, doc="design cutoff frequency (-3 dB per pass)", unit="Hz", gt=0)

    def check_fs(self, fs: float) -> str | None:
        """See base class."""
        return _below_nyquist(self.cutoff_hz, fs)

    def apply(self, x: np.ndarray, fs: float) -> np.ndarray:
        """See base class."""
        x = np.asarray(x, float)
        if x.size == 0:
            return x
        if not 0 < self.cutoff_hz < fs / 2:
            raise ValueError(f"cutoff {self.cutoff_hz} Hz must lie in (0, {fs / 2}) Hz at fs = {fs} Hz")
        sos = signal.butter(self.order, self.cutoff_hz, btype="highpass", fs=fs, output="sos")
        return signal.sosfiltfilt(sos, x)


def _below_nyquist(cutoff_hz: float, fs: float) -> str | None:
    if cutoff_hz < fs / 2:
        return None
    return f"cutoff_hz {cutoff_hz:g} Hz must be below half the sampling rate ({fs / 2:g} Hz)"


# ---------------------------------------------------------------- spectrum


@dataclass(frozen=True)
class Spectrum:
    """One-sided power spectral density of the planar signal.

    ``power`` is a density in g^2/Hz at the bin frequencies ``freqs``; ``resolution_hz`` is the bin
    width (fs / N), so ``sum(power) * resolution_hz`` is the variance in g^2.
    """

    freqs: np.ndarray
    power: np.ndarray
    resolution_hz: float

    def above(self, cutoff_hz: float) -> Spectrum:
        """Drop bins below ``cutoff_hz`` (the default extractor discards < 0.05 Hz)."""
        keep = self.freqs >= cutoff_hz
        return Spectrum(self.freqs[keep], self.power[keep], self.resolution_hz)


def _hamming(n: int) -> np.ndarray:
    if n <= 1:
        raise ValueError("signal length must be > 1")
    return 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(n, dtype=float) / (n - 1))


@stage("spectrum", group="dada.spectra")
class SpectrumEstimator(Component):
    """Estimate the planar PSD from the two in-plane axes."""

    @abstractmethod
    def estimate(self, x: np.ndarray, z: np.ndarray, fs: float) -> Spectrum:
        """PSD of the plane signal sampled at ``fs`` Hz."""


@component("summed_axis")
@dataclass(eq=False)
class SummedAxisSpectrum(SpectrumEstimator):
    """Sum of the two per-axis real one-sided Hamming-windowed periodograms.

    This is the trace of the 2x2 spectral matrix, so it is invariant to eigenvector sign flips and
    to any rotation within the plane. (A periodogram of the complex signal ``x + jz`` is not: its
    two half-spectra separate the two senses of rotation.)
    """

    def estimate(self, x: np.ndarray, z: np.ndarray, fs: float) -> Spectrum:
        """See base class."""
        return summed_spectrum([x, z], fs)


def summed_spectrum(channels: list[np.ndarray], fs: float) -> Spectrum:
    """Sum of the one-sided Hamming-windowed periodograms of real channels of equal length.

    For the two in-plane axes this is ``SummedAxisSpectrum``; for the three raw axes it is the
    trace of the 3x3 spectral matrix, invariant to any rotation of the sensor.
    """
    n = np.asarray(channels[0]).size
    w = _hamming(n)
    norm = float(np.dot(w, w))
    power = np.zeros(n // 2 + 1)
    for ch in channels:
        p = np.abs(np.fft.rfft(np.asarray(ch, float) * w, n=n)) ** 2 / norm
        p[1:] *= 2.0
        if n % 2 == 0:
            p[-1] /= 2.0  # Nyquist bin has no mirror
        power += p
    return Spectrum(np.arange(power.size, dtype=float) * fs / n, power / fs, fs / n)


# ---------------------------------------------------------------- spectral statistics


@stage("spectral_stats", group="dada.spectral_stats")
class SpectralStatistics(Component):
    """Summary statistics of a planar PSD (Prieto et al. 1996; Maurer & Peterka 2005 family)."""

    def power(self, s: Spectrum) -> float:
        """Total power PWR = sum G(f) df, in g^2 (the variance in the retained band)."""
        return float(np.sum(s.power)) * s.resolution_hz

    @abstractmethod
    def quantile_frequency(self, s: Spectrum, frac: float) -> float:
        """Frequency below which ``frac`` of the power lies (F50, F95)."""

    @abstractmethod
    def centroid(self, s: Spectrum) -> float:
        """Spectral centroid frequency."""

    def dispersion(self, s: Spectrum) -> float:
        """sqrt(1 - u1^2 / (u0 u2)), u_k = sum f^k G(f)."""
        u0, u1, u2 = (float(np.sum(s.freqs**k * s.power)) for k in range(3))
        if u0 <= 0 or u2 <= 0:
            return np.nan
        return float(np.sqrt(max(0.0, 1.0 - u1 * u1 / (u0 * u2))))


@component("published")
@dataclass(eq=False)
class PublishedSpectralStatistics(SpectralStatistics):
    """Definitions as published by Prieto et al. (1996) and Huang et al. (2019).

    F_q = min{f : sum_{f' <= f} G(f') >= q * sum G};  centroid = sqrt(u2 / u0).
    """

    def quantile_frequency(self, s: Spectrum, frac: float) -> float:
        """See base class."""
        total = float(np.sum(s.power))
        if total <= 0:
            return np.nan
        i = int(np.searchsorted(np.cumsum(s.power), frac * total, side="left"))
        return float(s.freqs[min(i, s.freqs.size - 1)])

    def centroid(self, s: Spectrum) -> float:
        """See base class."""
        u0, u2 = float(np.sum(s.power)), float(np.sum(s.freqs**2 * s.power))
        return float(np.sqrt(u2 / u0)) if u0 > 0 else np.nan
