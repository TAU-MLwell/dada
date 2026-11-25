"""Simpler orientation-free features: comparators for the DADA shape metrics.

The question they answer is whether the planar posturography framing adds anything beyond
features that are also orientation-free but need no principal-axis plane. Three families are
computed per window, with the same low-pass filter and spectral statistics as the DADA pipeline:

- ``VM``: the centered vector magnitude ``|a(t)|``. Orientation-free by construction.
- ``S3D``: the three centered raw axes. The spectrum is the sum of the per-axis spectra (the trace
  of the 3x3 spectral matrix), invariant to any rotation on every window, with no eigengap
  condition. RMS is the square root of the total 3-D variance.
- ``GF``: a gravity frame. Vertical is the direction of the window-mean acceleration; horizontal
  is the plane orthogonal to it. The horizontal spectrum is the sum over two orthonormal
  horizontal axes, so the choice of those axes does not matter. Needs raw acceleration that still
  contains gravity; windows whose mean is below ``min_gravity_g`` get NaN.

Each family reports RMS, F50, F95, centroid frequency and frequency dispersion.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from dada.components import (
    PublishedSpectralStatistics,
    SignalFilter,
    SpectralStatistics,
    ZeroPhaseButterworthLowPass,
    summed_spectrum,
)
from dada.extractor import PRIMARY_CUTOFF_HZ

_STATS = ("RMS", "F50", "F95", "Centroid", "Dispersion")
_FAMILIES = (("VM", ""), ("S3D", ""), ("GF", "_V"), ("GF", "_H"))
BASELINE_FEATURE_NAMES: tuple[str, ...] = tuple(f"{fam}_{s}{sfx}" for fam, sfx in _FAMILIES for s in _STATS)


class BaselineExtractor:
    """Compute ``BASELINE_FEATURE_NAMES`` for one window of raw triaxial acceleration (g)."""

    def __init__(
        self,
        signal_filter: SignalFilter | None = None,
        spectral_stats: SpectralStatistics | None = None,
        low_freq_cutoff_hz: float = 0.05,
        min_gravity_g: float = 0.5,
    ) -> None:
        self.signal_filter = signal_filter or ZeroPhaseButterworthLowPass(order=4, cutoff_hz=PRIMARY_CUTOFF_HZ)
        self.stats = spectral_stats or PublishedSpectralStatistics()
        self.low_freq_cutoff_hz = low_freq_cutoff_hz
        self.min_gravity_g = min_gravity_g

    def extract(self, window: np.ndarray, fs: float) -> dict[str, float]:
        """Baseline features of a (3, N) or (N, 3) window sampled at ``fs`` Hz."""
        w = np.asarray(window, float)
        w = np.asfortranarray(w.T if w.shape[0] == 3 else w)  # results independent of memory order
        g = w.mean(axis=0)
        dyn = w - g
        vm = np.linalg.norm(w, axis=1)
        out = self._family("VM", "", [vm - vm.mean()], fs)
        out |= self._family("S3D", "", [dyn[:, k] for k in range(3)], fs)
        norm = float(np.linalg.norm(g))
        if norm < self.min_gravity_g:
            out |= {f"GF_{s}{sfx}": np.nan for sfx in ("_V", "_H") for s in _STATS}
            return out
        up = g / norm
        h1, h2 = _horizontal_basis(up)
        out |= self._family("GF", "_V", [dyn @ up], fs)
        out |= self._family("GF", "_H", [dyn @ h1, dyn @ h2], fs)
        return out

    def _family(self, prefix: str, suffix: str, channels: Sequence[np.ndarray], fs: float) -> dict[str, float]:
        filtered = [self.signal_filter.apply(np.asarray(c, float) - np.mean(c), fs) for c in channels]
        filtered = [c - c.mean() for c in filtered]
        rms = float(np.sqrt(np.mean(np.sum(np.square(filtered), axis=0))))
        spec = summed_spectrum(filtered, fs).above(self.low_freq_cutoff_hz)
        values = (
            rms,
            self.stats.quantile_frequency(spec, 0.5),
            self.stats.quantile_frequency(spec, 0.95),
            self.stats.centroid(spec),
            self.stats.dispersion(spec),
        )
        return {f"{prefix}_{s}{suffix}": float(v) for s, v in zip(_STATS, values, strict=True)}


def _horizontal_basis(up: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two orthonormal vectors spanning the plane orthogonal to the unit vector ``up``."""
    e = np.eye(3)[int(np.argmin(np.abs(up)))]
    h1 = e - (e @ up) * up
    h1 /= np.linalg.norm(h1)
    return h1, np.cross(up, h1)
