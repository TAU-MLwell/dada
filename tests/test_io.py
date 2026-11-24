from __future__ import annotations

import numpy as np
import pytest

from dada.io import ActiGraphCsvLoader, Recording
from synthetic_data import synthetic_recording, write_actigraph_csv


def test_loader_reads_data_start_and_metadata(actigraph_file):
    rec = ActiGraphCsvLoader(fs=30.0).load(actigraph_file)
    assert isinstance(rec, Recording)
    assert rec.participant == "P001" and rec.fs == 30.0
    assert rec.acc.shape == synthetic_recording().shape
    np.testing.assert_allclose(rec.acc, synthetic_recording(), atol=1e-4)
    assert rec.start is not None and rec.start.strftime("%Y-%m-%d %H:%M:%S") == "2020-01-12 00:00:00"


@pytest.mark.parametrize("column_header", [True, False])
def test_loader_finds_the_data_with_or_without_a_column_header(tmp_path, column_header):
    acc = synthetic_recording(minutes=1)
    p = write_actigraph_csv(tmp_path / "X_raw.csv", acc, column_header=column_header)
    np.testing.assert_allclose(ActiGraphCsvLoader(fs=30.0).load(p).acc, acc, atol=1e-4)


def test_loader_reads_the_rate_from_the_header_or_refuses_to_guess(tmp_path):
    acc = synthetic_recording(minutes=1)
    with_rate = write_actigraph_csv(tmp_path / "A_raw.csv.gz", acc, rate_in_header=True)
    without = write_actigraph_csv(tmp_path / "B_raw.csv.gz", acc)
    assert ActiGraphCsvLoader().load(with_rate).fs == 30.0
    with pytest.raises(ValueError, match="sampling rate"):
        ActiGraphCsvLoader().load(without)
    assert ActiGraphCsvLoader(fs=60.0).load(with_rate).fs == 60.0  # an explicit rate wins


def test_participant_id_pattern(tmp_path):
    p = write_actigraph_csv(tmp_path / "study_ID42_day1.csv.gz", synthetic_recording(minutes=1))
    assert ActiGraphCsvLoader(fs=30.0, id_pattern=r"(ID\d+)").load(p).participant == "ID42"


def test_loader_rejects_a_nonpositive_rate():
    with pytest.raises(ValueError):
        ActiGraphCsvLoader(fs=0)
