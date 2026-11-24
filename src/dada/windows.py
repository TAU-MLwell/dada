"""Selecting the windows DADA is computed on, from a continuous raw recording.

``AllWindowsSelector`` keeps every non-overlapping window. ``AnyMovementSelector`` splits the
recording into non-overlapping windows (30 s by default) and keeps every window in which the device
recorded any change: only windows whose samples are identical on all three axes are dropped. There
is no energy threshold and no walking detector, so the windows cover essentially all wear time,
mostly sitting, standing and lying (``gait_likeness`` quantifies how many look like walking). The
test compares the samples themselves: a literal ``SD > 0`` in floating point would also keep
constant windows, whose SD is round-off.

``StdThresholdSelector`` keeps windows whose vector-magnitude SD exceeds a threshold;
``GaitWindowSelector`` adds periodic-gait evidence on top of it. ``ExternalWindowSelector`` takes
window starts from another detector.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SelectedWindows:
    """Selected windows: ``starts`` (sample indices) and the (n, N, 3) data."""

    starts: np.ndarray
    data: np.ndarray
    fs: float

    @property
    def seconds(self) -> float:
        """Window length."""
        return self.data.shape[1] / self.fs if self.data.size else np.nan


class WindowSelector(ABC):
    """Choose analysis windows from a continuous (N, 3) recording in g."""

    @abstractmethod
    def select(self, acc: np.ndarray, fs: float) -> SelectedWindows:
        """Return the selected windows."""


def _tile(acc: np.ndarray, fs: float, window_s: float) -> np.ndarray:
    """Non-overlapping (k, n, 3) windows of a (N, 3) recording; a trailing partial window is dropped."""
    acc = np.asarray(acc, float)
    n = round(window_s * fs)
    k = acc.shape[0] // n
    return acc[: k * n].reshape(k, n, 3)


class AllWindowsSelector(WindowSelector):
    """Every non-overlapping window, with no selection (the trailing partial window is dropped)."""

    def __init__(self, window_s: float = 30.0) -> None:
        self.window_s = window_s

    def select(self, acc: np.ndarray, fs: float) -> SelectedWindows:
        """See base class."""
        w = _tile(acc, fs, self.window_s)
        return SelectedWindows(starts=np.arange(w.shape[0]) * w.shape[1], data=w, fs=fs)


class AnyMovementSelector(WindowSelector):
    """Non-overlapping windows with any recorded change in the signal (see the module docstring)."""

    def __init__(self, window_s: float = 30.0) -> None:
        self.window_s = window_s

    def select(self, acc: np.ndarray, fs: float) -> SelectedWindows:
        """See base class."""
        w = _tile(acc, fs, self.window_s)
        keep = np.flatnonzero(np.ptp(w, axis=1).max(axis=1) > 0)
        return SelectedWindows(starts=keep * w.shape[1], data=w[keep], fs=fs)


class StdThresholdSelector(WindowSelector):
    """Non-overlapping windows whose vector-magnitude SD exceeds ``sd_threshold_g``."""

    def __init__(self, window_s: float, sd_threshold_g: float) -> None:
        self.window_s = window_s
        self.sd_threshold_g = sd_threshold_g

    def select(self, acc: np.ndarray, fs: float) -> SelectedWindows:
        """See base class."""
        w = _tile(acc, fs, self.window_s)
        sd = np.linalg.norm(w, axis=2).std(axis=1)
        keep = np.flatnonzero(sd > self.sd_threshold_g)
        return SelectedWindows(starts=keep * w.shape[1], data=w[keep], fs=fs)


@dataclass(frozen=True)
class GaitLikeness:
    """Per-window evidence of walking."""

    step_regularity: np.ndarray  # unbiased autocorrelation of VM at the step lag (0.3-0.8 s)
    cadence_band_share: np.ndarray  # share of VM power in 1.4-2.5 Hz (typical step frequencies)


def gait_likeness(windows: SelectedWindows) -> GaitLikeness:
    """Walking evidence for each selected window (vector magnitude based, orientation-free)."""
    fs = windows.fs
    vm = np.linalg.norm(windows.data, axis=2)
    vm = vm - vm.mean(axis=1, keepdims=True)
    n = vm.shape[1]
    lo, hi = round(0.3 * fs), round(0.8 * fs)
    reg = np.empty(vm.shape[0])
    for i, x in enumerate(vm):
        full = np.correlate(x, x, mode="full")[n - 1 :]
        ac = full / (n - np.arange(n)) / (full[0] / n) if full[0] > 0 else np.zeros(n)
        reg[i] = ac[lo:hi].max()
    f = np.fft.rfftfreq(n, 1 / fs)
    p = np.abs(np.fft.rfft(vm, axis=1)) ** 2
    band = (f >= 1.4) & (f <= 2.5)
    with np.errstate(invalid="ignore", divide="ignore"):
        share = p[:, band].sum(1) / p[:, f > 0.3].sum(1)
    return GaitLikeness(step_regularity=reg, cadence_band_share=share)


class GaitWindowSelector(WindowSelector):
    """Walking-like windows: an SD threshold plus periodic-gait evidence.

    A window is kept when its vector-magnitude SD exceeds ``sd_threshold_g``, its step regularity
    (unbiased VM autocorrelation at a 0.3-0.8 s lag) is at least ``min_step_regularity``, and at least
    ``min_cadence_share`` of its VM power lies in 1.4-2.5 Hz. Defaults are deliberately lenient for
    free-living older adults; tune them for other populations or sensor sites.
    """

    def __init__(
        self,
        window_s: float = 10.0,
        sd_threshold_g: float = 0.1,
        min_step_regularity: float = 0.5,
        min_cadence_share: float = 0.35,
    ) -> None:
        self.base = StdThresholdSelector(window_s, sd_threshold_g)
        self.min_step_regularity = min_step_regularity
        self.min_cadence_share = min_cadence_share

    def select(self, acc: np.ndarray, fs: float) -> SelectedWindows:
        """See base class."""
        active = self.base.select(acc, fs)
        if active.starts.size == 0:
            return active
        g = gait_likeness(active)
        keep = (g.step_regularity >= self.min_step_regularity) & (
            np.nan_to_num(g.cadence_band_share, nan=0.0) >= self.min_cadence_share
        )
        return SelectedWindows(starts=active.starts[keep], data=active.data[keep], fs=fs)


class ExternalWindowSelector(WindowSelector):
    """Windows given by an external detector (e.g. a gait-bout detector's 10-s windows).

    ``start_samples`` are window starts in samples from the recording start.
    """

    def __init__(self, start_samples: np.ndarray, window_s: float = 10.0) -> None:
        self.start_samples = np.asarray(start_samples, int)
        self.window_s = window_s

    def select(self, acc: np.ndarray, fs: float) -> SelectedWindows:
        """See base class."""
        n = round(self.window_s * fs)
        starts = self.start_samples[(self.start_samples >= 0) & (self.start_samples + n <= acc.shape[0])]
        data = np.stack([acc[s : s + n] for s in starts]) if starts.size else np.empty((0, n, 3))
        return SelectedWindows(starts=starts, data=data, fs=fs)


@dataclass(frozen=True)
class WindowDescriptors:
    """Per-window posture descriptors: slow (posture) share and tilt of the gravity direction."""

    slow_share: np.ndarray  # share of 3-D dynamic variance below ``slow_hz`` (posture / gravity re-orientation)
    tilt_max_deg: np.ndarray  # max angle between the smoothed gravity direction and its window mean


def window_descriptors(windows: SelectedWindows, slow_hz: float = 0.5, tilt_hz: float = 0.3) -> WindowDescriptors:
    """Compute ``WindowDescriptors`` for each selected window."""
    from scipy import signal

    fs = windows.fs
    sos_slow = signal.butter(4, slow_hz, fs=fs, output="sos")
    sos_tilt = signal.butter(2, tilt_hz, fs=fs, output="sos")
    slow, tilt = [], []
    for w in windows.data:
        d = w - w.mean(axis=0)
        low = signal.sosfiltfilt(sos_slow, d, axis=0)
        total = float((d**2).sum())
        slow.append(float((low**2).sum()) / total if total > 0 else np.nan)
        g = signal.sosfiltfilt(sos_tilt, w, axis=0)
        u = g / np.linalg.norm(g, axis=1, keepdims=True)
        m = u.mean(axis=0)
        m /= np.linalg.norm(m)
        tilt.append(float(np.degrees(np.arccos(np.clip(u @ m, -1.0, 1.0))).max()))
    return WindowDescriptors(slow_share=np.asarray(slow), tilt_max_deg=np.asarray(tilt))
