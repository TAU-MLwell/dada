"""The README's Python examples run as written, on synthetic files in the documented layout."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

from synthetic_data import synthetic_recording, write_actigraph_csv

README = Path(__file__).resolve().parents[1] / "README.md"


def test_readme_examples_run(tmp_path):
    blocks = re.findall(r"```python\n(.*?)```", README.read_text(), flags=re.DOTALL)
    assert len(blocks) >= 4
    (tmp_path / "data").mkdir()
    for i in range(3):
        write_actigraph_csv(tmp_path / "data" / f"P00{i + 1}_raw.csv.gz", synthetic_recording(minutes=6, seed=i))
    script = tmp_path / "readme_examples.py"
    script.write_text("\n\n".join(blocks))
    cmd = [sys.executable, str(script)]  # the repository's own README examples
    run = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True, timeout=600)  # noqa: S603
    assert run.returncode == 0, run.stderr
    features = pd.read_csv(tmp_path / "dada_features.csv", index_col="participant")
    assert list(features.index) == ["P001", "P002", "P003"]
    assert features.shape[1] == 3 + 136
