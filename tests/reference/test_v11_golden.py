"""The current code reproduces the v1.1.0 release on the example recordings.

The CI job ``v11-equivalence`` checks this against the release code itself, bit for bit. This test
runs everywhere, against the person-level rows saved from the release in ``golden_v1_1.json``. It
allows a tiny relative tolerance, because another NumPy or SciPy version can change the last digits.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import v11_reference as ref

GOLDEN = Path(__file__).with_name("golden_v1_1.json")


@pytest.fixture(scope="module")
def golden() -> dict:
    return json.loads(GOLDEN.read_text())


@pytest.fixture(scope="module")
def current() -> dict[str, np.ndarray]:
    return ref.compute()


def test_golden_file_is_from_the_release(golden):
    assert golden["dada_version"] == "1.1.0"
    assert len(golden["person"]) == 4 * len(ref.EXTRACTORS)


def test_person_rows_match_the_release(golden, current):
    for key, row in golden["person"].items():
        assert current[f"{key}/person_columns"].tolist() == golden["person_columns"], key
        assert current[f"{key}/counts"].tolist() == golden["counts"][key], key
        expected = np.array([np.nan if v is None else v for v in row])
        np.testing.assert_allclose(current[f"{key}/person"], expected, rtol=1e-10, atol=0, err_msg=key)


def test_compare_reports_a_single_changed_value(current):
    changed = {k: v.copy() for k, v in current.items()}
    assert np.isfinite(changed["P01/default/windows"][20, 5])  # P01 starts with 3 min of idle (NaN) windows
    changed["P01/default/windows"][20, 5] *= 1 + 1e-15
    assert ref.compare(current, current) == []
    (problem,) = ref.compare(current, changed)
    assert problem.startswith("P01/default/windows: 1 of ")
