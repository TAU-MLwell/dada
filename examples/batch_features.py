"""Helper for ``02_many_recordings.ipynb``.

A process pool sends work to other Python processes, which must be able to *import* the function
they run. A function defined in a notebook cell cannot be imported, so the per-file function lives
in this small module next to the notebook. In a script, a top-level function works the same way
(see the README).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from dada import ActiGraphCsvLoader, AnyMovementSelector, extract_recording


def features_of(path: str | Path) -> pd.Series:
    """Load one ActiGraph CSV file and return its row: participant, window counts and features."""
    rec = ActiGraphCsvLoader().load(path)
    return extract_recording(rec, selector=AnyMovementSelector()).row()
