"""Results do not depend on how a window is laid out in memory.

NumPy sums a C-ordered and a Fortran-ordered array in a different order, so without care the same
window gives results that differ in the last bits. That is what made parallel extraction, whose
windows arrive as pickled C-ordered copies, differ from serial extraction.
"""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pytest

from dada import SwayFeatureExtractor
from dada.baselines import BaselineExtractor
from dada.gait_quality import GaitQualityExtractor
from synthetic_data import synthetic_recording

FS = 30.0
N = 900  # one 30-s window


def _layouts() -> dict[str, np.ndarray]:
    """The same (N, 3) window in five memory layouts."""
    rec = synthetic_recording(minutes=3, still_minutes=0)  # (N, 3), C-ordered
    fortran_rec = np.asfortranarray(rec)  # the layout ActiGraphCsvLoader returns
    window = rec[2 * N : 3 * N]
    return {
        "C-ordered": np.ascontiguousarray(window),
        "Fortran-ordered": np.asfortranarray(window),
        "view of a C-ordered recording": window,
        "view of a Fortran-ordered recording": fortran_rec[2 * N : 3 * N],
        "(3, N) transposed": np.ascontiguousarray(window.T),
    }


def _bits(values: dict[str, float]) -> dict[str, bytes]:
    return {k: np.float64(v).tobytes() for k, v in values.items()}


EXTRACTORS = {
    "posturography": lambda w: SwayFeatureExtractor().extract(w, fs=FS).to_dict(),
    "primary": lambda w: SwayFeatureExtractor.primary().extract(w, fs=FS).to_dict(),
    "posture_removed": lambda w: SwayFeatureExtractor.posture_removed().extract(w, fs=FS).to_dict(),
    "gravity_horizontal": lambda w: SwayFeatureExtractor.gravity_horizontal().extract(w, fs=FS).to_dict(),
    "baselines": lambda w: BaselineExtractor().extract(w, FS),
    "gait_quality": lambda w: asdict(GaitQualityExtractor().extract(w, FS)),
}


@pytest.mark.parametrize("name", EXTRACTORS)
def test_every_layout_gives_identical_bits(name):
    extract = EXTRACTORS[name]
    layouts = _layouts()
    reference = _bits(extract(layouts["view of a Fortran-ordered recording"]))
    for layout, window in layouts.items():
        assert _bits(extract(window)) == reference, f"{name}: {layout}"
