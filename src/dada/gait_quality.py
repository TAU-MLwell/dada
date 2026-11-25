"""Established trunk-accelerometry gait measures, as comparators for DADA.

Computed per window from raw triaxial acceleration (g) of a trunk/pelvis sensor:

- Frame: vertical = direction of the window-mean acceleration (gravity); AP and ML = principal and
  secondary horizontal axes. Single uncalibrated sensors cannot tell AP from ML with certainty, so
  "AP" means the horizontal axis of largest variance.
- Per-axis RMS (vertical, AP, ML) of the dynamic acceleration.
- Cadence, and step and stride regularity from the unbiased autocorrelation of vertical acceleration
  (Moe-Nilssen & Helbostad 2004). Step symmetry = step regularity / stride regularity.
- Harmonic ratios, vertical and AP (Bellanca et al. 2013): even / odd stride harmonics.
- Step-time coefficient of variation, from peaks of low-passed vertical acceleration.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import signal

GAIT_QUALITY_NAMES: tuple[str, ...] = (
    "Cadence",
    "StepRegularity",
    "StrideRegularity",
    "StepSymmetry",
    "HarmonicRatioV",
    "HarmonicRatioAP",
    "StepTimeCV",
    "RMS_V",
    "RMS_AP",
    "RMS_ML",
)


@dataclass(frozen=True)
class GaitQuality:
    """Established gait measures for one window (cadence in steps/min, RMS in g)."""

    cadence: float
    step_regularity: float
    stride_regularity: float
    step_symmetry: float
    harmonic_ratio_v: float
    harmonic_ratio_ap: float
    step_time_cv: float
    rms_v: float
    rms_ap: float
    rms_ml: float

    def to_dict(self) -> dict[str, float]:
        """Keyed by ``GAIT_QUALITY_NAMES``."""
        return dict(zip(GAIT_QUALITY_NAMES, asdict(self).values(), strict=True))


class GaitQualityExtractor:
    """Compute ``GaitQuality`` from one window of raw acceleration."""

    def __init__(
        self, step_period_s: tuple[float, float] = (0.3, 0.8), n_harmonics: int = 10, step_lowpass_hz: float = 3.0
    ) -> None:
        self.step_period_s = step_period_s
        self.n_harmonics = n_harmonics
        self.step_lowpass_hz = step_lowpass_hz

    @staticmethod
    def gravity_frame(window: np.ndarray) -> np.ndarray:
        """(N, 3) dynamic acceleration in [vertical, AP, ML] coordinates."""
        w = np.asarray(window, float)
        x = np.asfortranarray(w.T if w.shape[0] == 3 else w)  # results independent of memory order
        g = x.mean(axis=0)
        up = g / np.linalg.norm(g)
        dyn = x - g
        proj = np.eye(3) - np.outer(up, up)
        vals, vecs = np.linalg.eigh(proj @ np.cov(dyn, rowvar=False) @ proj)
        h = vecs[:, np.argsort(vals)[::-1][:2]]
        return np.column_stack([dyn @ up, dyn @ h[:, 0], dyn @ h[:, 1]])

    @staticmethod
    def _unbiased_autocorr(x: np.ndarray) -> np.ndarray:
        x = x - x.mean()
        n = x.size
        full = np.correlate(x, x, mode="full")[n - 1 :]
        return full / (n - np.arange(n)) / (full[0] / n)

    def extract(self, window: np.ndarray, fs: float) -> GaitQuality:
        """Measures for one window sampled at ``fs`` Hz."""
        f = self.gravity_frame(window)
        v, ap = f[:, 0], f[:, 1]
        rms = np.sqrt(np.mean(f**2, axis=0))
        ac = self._unbiased_autocorr(v)
        lo, hi = (round(p * fs) for p in self.step_period_s)
        hi = min(hi, ac.size // 2 - 1)
        nan = np.nan
        if hi <= lo:
            return GaitQuality(nan, nan, nan, nan, nan, nan, nan, *rms)
        step_lag = lo + int(np.argmax(ac[lo:hi]))
        stride_lo, stride_hi = round(1.6 * step_lag), min(round(2.4 * step_lag), ac.size - 1)
        stride_lag = stride_lo + int(np.argmax(ac[stride_lo:stride_hi])) if stride_hi > stride_lo else 2 * step_lag
        step_reg, stride_reg = float(ac[step_lag]), float(ac[min(stride_lag, ac.size - 1)])
        stride_hz = fs / stride_lag
        return GaitQuality(
            cadence=60.0 * fs / step_lag,
            step_regularity=step_reg,
            stride_regularity=stride_reg,
            step_symmetry=step_reg / stride_reg if stride_reg > 0 else nan,
            harmonic_ratio_v=self._harmonic_ratio(v, fs, stride_hz, even_over_odd=True),
            harmonic_ratio_ap=self._harmonic_ratio(ap, fs, stride_hz, even_over_odd=True),
            step_time_cv=self._step_time_cv(v, fs, step_lag),
            rms_v=float(rms[0]),
            rms_ap=float(rms[1]),
            rms_ml=float(rms[2]),
        )

    def _harmonic_ratio(self, x: np.ndarray, fs: float, stride_hz: float, even_over_odd: bool) -> float:
        n = x.size
        spec = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(n), n=8 * n))
        freqs = np.fft.rfftfreq(8 * n, 1 / fs)
        harmonics = []
        for k in range(1, self.n_harmonics + 1):
            fk = k * stride_hz
            if fk >= fs / 2:
                break
            harmonics.append(spec[np.argmin(np.abs(freqs - fk))])
        amps = np.asarray(harmonics, dtype=float)
        even, odd = float(amps[1::2].sum()), float(amps[0::2].sum())
        if even_over_odd:
            return float(even / odd) if odd > 0 else np.nan
        return float(odd / even) if even > 0 else np.nan

    def _step_time_cv(self, v: np.ndarray, fs: float, step_lag: int) -> float:
        sos = signal.butter(4, self.step_lowpass_hz, fs=fs, output="sos")
        smooth = signal.sosfiltfilt(sos, v)
        peaks, _ = signal.find_peaks(smooth, distance=max(1, int(0.6 * step_lag)))
        steps = np.diff(peaks) / fs
        if steps.size < 3:
            return np.nan
        return float(steps.std(ddof=1) / steps.mean())
