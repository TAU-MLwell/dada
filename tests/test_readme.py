"""The documented Python examples run as written, on synthetic files in the documented layout."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from synthetic_data import synthetic_recording, write_actigraph_csv

ROOT = Path(__file__).resolve().parents[1]
PAGES = ["README.md", "docs/usage.md", "docs/metrics.md"]
WRITES_COHORT_TABLE = {"README.md", "docs/usage.md"}


@pytest.mark.parametrize("page", PAGES)
def test_documented_examples_run(page, tmp_path):
    blocks = re.findall(r"```python\n(.*?)```", (ROOT / page).read_text(), flags=re.DOTALL)
    assert blocks, f"{page} has no Python examples"
    (tmp_path / "data").mkdir()
    for i in range(3):
        write_actigraph_csv(tmp_path / "data" / f"P00{i + 1}_raw.csv.gz", synthetic_recording(minutes=6, seed=i))
    script = tmp_path / "examples.py"
    script.write_text("\n\n".join(blocks))  # a page's examples run in order, as one script
    cmd = [sys.executable, str(script)]  # the repository's own documented examples
    run = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True, timeout=600)  # noqa: S603
    assert run.returncode == 0, run.stderr
    if page in WRITES_COHORT_TABLE:
        features = pd.read_csv(tmp_path / "dada_features.csv", index_col="participant")
        assert list(features.index) == ["P001", "P002", "P003"]
        assert features.shape[1] == 3 + 136
