"""Write the synthetic example recordings used by the notebooks in this folder.

Each file imitates a hip-worn ActiGraph in the raw-data CSV export format: 30 Hz, three axes in g,
three decimals. Every simulated participant follows a fixed schedule of an idle (unworn) device,
lying, sitting, quiet standing and walking, and wears the device rotated in a different way.

The signal models are deliberately simple:
- quiet standing is an inverted pendulum driven by low-passed noise;
- walking is a sum of step- and stride-frequency harmonics with a drifting cadence;
- sitting and lying add small movements and breathing.

They give every stage of DADA something to work on, but they are **not physiological data**, and the
feature values computed from them carry no clinical meaning.

Run from this folder to rebuild ``data/``::

    python make_example_data.py

The output is deterministic: the gzip header carries no timestamp, so the same NumPy and SciPy
versions rebuild the same bytes.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation

FS = 30.0  # Hz
G = 9.81  # m/s^2 per g
COM_HEIGHT_M = 1.0  # inverted-pendulum height for the standing-sway model
TRANSITION_S = 2.0  # posture changes are smoothed over this long
SENSOR_NOISE_G = 0.002  # white noise of the worn device
IDLE_READING_G = (0.016, -0.031, 0.998)  # an unworn device lying still repeats one exact sample
START_DATE, START_TIME = "2024-01-01", "08:00:00"

# Gravity direction in the body frame (mediolateral, vertical, anteroposterior) for each activity.
_TILT = np.radians(25.0)  # reclined pelvis while sitting
_LEAN = np.radians(5.0)  # forward trunk lean while walking
POSTURE = {
    "idle": (0.0, 1.0, 0.0),  # overwritten by IDLE_READING_G
    "lying": (0.0, 0.0, -1.0),
    "sitting": (0.0, np.cos(_TILT), -np.sin(_TILT)),
    "standing": (0.0, 1.0, 0.0),
    "walking": (0.0, np.cos(_LEAN), np.sin(_LEAN)),
}


@dataclass(frozen=True)
class Participant:
    """One simulated participant: activity schedule, sway, gait and how the device is worn."""

    pid: str
    schedule: tuple[tuple[str, float], ...]  # (activity, minutes), in order
    sway_mm: tuple[float, float]  # RMS centre-of-mass displacement while standing, (ML, AP)
    sway_hz: float  # corner frequency of the sway process
    step_hz: float  # walking cadence, steps per second
    mount_deg: tuple[float, float, float]  # device rotation on the body, extrinsic x-y-z Euler angles
    seed: int


PARTICIPANTS = (
    Participant(
        "P01",
        (("idle", 3), ("sitting", 7), ("standing", 4), ("walking", 4), ("standing", 3), ("walking", 5),
         ("sitting", 6), ("lying", 5), ("standing", 3)),
        sway_mm=(2.5, 4.0), sway_hz=0.5, step_hz=1.9, mount_deg=(0.0, 0.0, 10.0), seed=1,
    ),
    Participant(
        "P02",
        (("idle", 2), ("lying", 6), ("sitting", 8), ("standing", 5), ("walking", 3), ("standing", 4),
         ("sitting", 7), ("walking", 2), ("standing", 3)),
        sway_mm=(5.0, 7.0), sway_hz=0.4, step_hz=1.7, mount_deg=(20.0, -15.0, 25.0), seed=2,
    ),
    Participant(
        "P03",
        (("idle", 4), ("sitting", 5), ("walking", 8), ("standing", 3), ("walking", 6), ("sitting", 8),
         ("standing", 4), ("idle", 2)),
        sway_mm=(2.0, 3.0), sway_hz=0.6, step_hz=2.0, mount_deg=(180.0, 0.0, 5.0), seed=3,
    ),
    Participant(
        "P04",
        (("idle", 3), ("sitting", 10), ("standing", 6), ("walking", 2), ("standing", 5), ("sitting", 9),
         ("lying", 5)),
        sway_mm=(7.0, 9.0), sway_hz=0.35, step_hz=1.6, mount_deg=(0.0, 40.0, -30.0), seed=4,
    ),
)  # fmt: skip


def _lowpassed_noise(rng: np.random.Generator, n: int, cutoff_hz: float, columns: int = 1) -> np.ndarray:
    """Unit-variance noise, low-passed at ``cutoff_hz`` (zero phase), shape (n, columns)."""
    pad = int(10 * FS / cutoff_hz)
    sos = butter(2, cutoff_hz, fs=FS, output="sos")
    x = sosfiltfilt(sos, rng.standard_normal((n + 2 * pad, columns)), axis=0)[pad:-pad]
    return x / x.std(axis=0)


def _standing(rng: np.random.Generator, n: int, p: Participant) -> np.ndarray:
    """Horizontal acceleration (g) of an inverted pendulum: gravity projection of the tilt + linear term."""
    d = _lowpassed_noise(rng, n, p.sway_hz, columns=2) * np.asarray(p.sway_mm) / 1000.0  # (ML, AP), m
    accel = np.gradient(np.gradient(d, 1 / FS, axis=0), 1 / FS, axis=0) / G
    horizontal = d / COM_HEIGHT_M + accel
    return np.column_stack([horizontal[:, 0], np.zeros(n), horizontal[:, 1]])


def _walking(rng: np.random.Generator, n: int, p: Participant) -> np.ndarray:
    """Step- and stride-frequency harmonics with a slowly drifting cadence and amplitude (g)."""
    cadence = p.step_hz * (1.0 + 0.03 * _lowpassed_noise(rng, n, 0.05)[:, 0])
    phase = 2 * np.pi * np.cumsum(cadence) / FS
    amp = 1.0 + 0.1 * _lowpassed_noise(rng, n, 0.1)[:, 0]
    ml = 0.08 * np.sin(phase / 2 + 0.3) + 0.03 * np.sin(1.5 * phase + 0.7)
    v = 0.25 * np.sin(phase) + 0.08 * np.sin(2 * phase + 0.6)
    ap = 0.15 * np.sin(phase + 0.8) + 0.05 * np.sin(2 * phase + 1.9)
    return amp[:, None] * np.column_stack([ml, v, ap]) + 0.02 * rng.standard_normal((n, 3))


def _sitting(rng: np.random.Generator, n: int) -> np.ndarray:
    """Small movements plus a posture adjustment (a 2-s burst) about every 90 s (g)."""
    x = 0.003 * _lowpassed_noise(rng, n, 2.0, columns=3)
    for start in range(int(rng.uniform(20, 60) * FS), n - int(2 * FS), int(90 * FS)):
        burst = np.hanning(int(2 * FS))[:, None] * 0.05 * _lowpassed_noise(rng, int(2 * FS), 3.0, columns=3)
        x[start : start + burst.shape[0]] += burst
    return x


def _lying(rng: np.random.Generator, n: int) -> np.ndarray:
    """Breathing at about 0.25 Hz plus small movements (g)."""
    t = np.arange(n) / FS
    breathing = 0.003 * np.sin(2 * np.pi * rng.uniform(0.22, 0.28) * t)
    return np.column_stack([np.zeros(n), breathing, 0.5 * breathing]) + 0.001 * _lowpassed_noise(rng, n, 1.0, 3)


def _smooth_rows(x: np.ndarray, seconds: float) -> np.ndarray:
    """Moving average of each column over ``seconds``, with the edges held."""
    k = max(int(seconds * FS), 1)
    padded = np.pad(x, ((k, k), (0, 0)), mode="edge")
    kernel = np.ones(k) / k
    return np.column_stack([np.convolve(padded[:, j], kernel, mode="same")[k:-k] for j in range(x.shape[1])])


def simulate(p: Participant) -> tuple[np.ndarray, list[tuple[str, float, float]]]:
    """Return the (N, 3) recording in g (sensor frame, rounded to 1 mg) and its activity segments."""
    rng = np.random.default_rng(p.seed)
    segments, t0 = [], 0.0
    for activity, minutes in p.schedule:
        segments.append((activity, t0, t0 + 60.0 * minutes))
        t0 += 60.0 * minutes
    n = round(t0 * FS)
    gravity, motion = np.zeros((n, 3)), np.zeros((n, 3))
    idle = np.zeros(n, bool)
    for activity, a, b in segments:
        i, j = round(a * FS), round(b * FS)
        gravity[i:j] = POSTURE[activity]
        if activity == "standing":
            motion[i:j] = _standing(rng, j - i, p)
        elif activity == "walking":
            motion[i:j] = _walking(rng, j - i, p)
        elif activity == "sitting":
            motion[i:j] = _sitting(rng, j - i)
        elif activity == "lying":
            motion[i:j] = _lying(rng, j - i)
        idle[i:j] = activity == "idle"
    gravity = _smooth_rows(gravity, TRANSITION_S)
    gravity /= np.linalg.norm(gravity, axis=1, keepdims=True)
    body = gravity + motion + SENSOR_NOISE_G * rng.standard_normal((n, 3))
    sensor = body @ Rotation.from_euler("xyz", p.mount_deg, degrees=True).as_matrix().T
    sensor[idle] = IDLE_READING_G
    return np.round(sensor, 3) + 0.0, segments  # + 0.0 turns -0.0 into 0.0


def actigraph_csv(acc: np.ndarray, fs: float = FS) -> str:
    """Text of an ActiGraph raw-data CSV export: the ActiLife preamble, a column header, then X, Y, Z."""
    preamble = [
        f"------------ Data File Created By ActiGraph GT3X+ ActiLife v6.13.4 Firmware v3.2.1 at {fs:g} Hz ---------",
        "Serial Number: EXAMPLE0001",
        f"Start Time {START_TIME}",
        f"Start Date {START_DATE}",
        "Epoch Period (hh:mm:ss) 00:00:00",
        "Download Time 08:00:00",
        "Download Date 2024-01-08",
        "Current Memory Address: 0",
        "Current Battery Voltage: 4.10     Mode = 12",
        "--------------------------------------------------",
    ]
    buf = io.StringIO()
    buf.write("\n".join(f'"{line}","",""' for line in preamble) + "\n")
    buf.write('"Accelerometer X","Accelerometer Y","Accelerometer Z"\n')
    np.savetxt(buf, acc, fmt="%.3f", delimiter=",")
    return buf.getvalue()


def write_gzip(path: Path, text: str) -> None:
    """Write ``text`` gzipped, with no file name or timestamp in the header (reproducible bytes)."""
    with path.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
        gz.write(text.encode("ascii"))


def main(out_dir: Path) -> None:
    """Write one ``<pid>_raw.csv.gz`` per participant and ``activities.csv`` to ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in PARTICIPANTS:
        acc, segments = simulate(p)
        write_gzip(out_dir / f"{p.pid}_raw.csv.gz", actigraph_csv(acc))
        rows += [(p.pid, activity, f"{a:g}", f"{b:g}") for activity, a, b in segments]
        print(f"{p.pid}: {acc.shape[0]} samples ({acc.shape[0] / FS / 60:g} min)")
    with (out_dir / "activities.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["participant", "activity", "start_s", "end_s"])
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "data")
    main(parser.parse_args().out)
