"""Shared fixtures (helpers live in ``synthetic_data.py``)."""

from __future__ import annotations

from pathlib import Path

import pytest

from synthetic_data import synthetic_recording, write_actigraph_csv


@pytest.fixture
def actigraph_file(tmp_path: Path) -> Path:
    return write_actigraph_csv(tmp_path / "P001_raw.csv.gz", synthetic_recording())
