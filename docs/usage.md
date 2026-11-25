# Usage guide

From raw recordings to features: the input format, one recording, many recordings, parallel runs,
and how to choose the windows. Every example on this page runs as written in the test suite, on
synthetic files in the documented format.

## Input

DADA currently reads the **ActiGraph raw-data CSV export** (`.csv` or `.csv.gz`). That is a text
preamble followed by X, Y and Z in g, with or without a column-header row, and no timestamp column.
- Give the sampling rate explicitly with `ActiGraphCsvLoader(fs=...)`. Otherwise it is read from
  the header ("... at 30 Hz ..."), and if the header does not state it the loader raises an error
  rather than guess.
- The participant ID is the file-name prefix before the first `_` or `.`, or set it with
  `id_pattern`.

Other formats can be added as a `RecordingLoader` subclass; see [limitations.md](limitations.md).
Data already in memory can be wrapped directly as `Recording(participant, acc, fs)`, with `acc` an
(N, 3) array in g.

## One recording

```python
from dada import ActiGraphCsvLoader, AnyMovementSelector, extract_recording

loader = ActiGraphCsvLoader(fs=30.0)  # the sampling rate of your files
rec = loader.load("data/P001_raw.csv.gz")
out = extract_recording(rec, selector=AnyMovementSelector(window_s=30.0))

print(out.person.head())  # pandas Series: the 136 person-level features
print(out.windows.head())  # DataFrame: one row per window (start_sample, start_s, 17 metrics)
print(out.row().head())  # participant ID, window counts, then the 136 features
```

`extract_recording` returns:

| Attribute | Content |
|---|---|
| `out.person` | the person-level features (136 with the default summary) |
| `out.windows` | one row per selected window: `start_sample`, `start_s` and the 17 metrics |
| `out.n_windows_total`, `out.n_windows_selected`, `out.n_windows_used` | complete windows in the recording, windows kept by the selector, and selected windows with finite metrics |
| `out.row()` | the participant ID, the three counts and the person-level features, as one row for a cohort table |

**Defaults:**
- `selector=None` uses every complete 30-s window (`AllWindowsSelector`), with no preprocessing.
  Windows in which the device recorded no change at all (identical samples on all three axes) have
  no defined plane or spectrum, so they get NaN and are left out of the person-level summary.
  `AnyMovementSelector` drops them before extraction.
- The per-window metrics use the default `posturography` preset (see
  [Metrics and presets](metrics.md#presets)).

## Many recordings

```python
from pathlib import Path

import pandas as pd

paths = sorted(Path("data").glob("*.csv.gz"))
rows = [extract_recording(loader.load(p), selector=AnyMovementSelector()).row() for p in paths]
features = pd.DataFrame(rows).set_index("participant")
features.to_csv("dada_features.csv")
```

## In parallel

Extraction costs about 0.5–1 ms per 30-s window at 30 Hz on one core, roughly one second per
recorded day, so about 10 s for a week-long recording. For a cohort, **parallelise across files**:

```python
from concurrent.futures import ProcessPoolExecutor


def features_of(path):
    rec = ActiGraphCsvLoader(fs=30.0).load(path)
    return extract_recording(rec, selector=AnyMovementSelector()).row()


if __name__ == "__main__":  # required for process pools on macOS and Windows
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(features_of, paths))
    features = pd.DataFrame(rows).set_index("participant")

    # A single very long recording can instead be split across windows:
    out = extract_recording(rec, selector=AnyMovementSelector(), workers=4, chunk_size=256)
```

**Parallel across windows.** `workers > 1` sends chunks of `chunk_size` windows to separate
processes. The result is identical to `workers=1`. It only pays off for long recordings (tens of
thousands of windows), because starting processes and passing data costs more than computing a
few hundred windows.

**Thread oversubscription.** When you run many processes, set `OMP_NUM_THREADS=1` (and the same for
`OPENBLAS_NUM_THREADS` / `MKL_NUM_THREADS`), or install the `parallel` extra (`threadpoolctl`). This
stops each process from also starting its own BLAS threads.

## Choosing windows

Which windows to analyse is a study's choice, so the selectors in `dada.windows` are
interchangeable:

| Selector | Keeps |
|---|---|
| `AllWindowsSelector(window_s=30.0)` | every complete window (the default) |
| `AnyMovementSelector(window_s=30.0)` | windows with any recorded change in the signal |
| `StdThresholdSelector(window_s, sd_threshold_g)` | windows whose vector-magnitude SD exceeds a threshold |
| `GaitWindowSelector()` | walking-like windows: an SD threshold plus periodic-gait evidence (10-s windows by default) |
| `ExternalWindowSelector` | windows given by an external detector, such as a gait-bout detector |

Your own rule is a subclass of `dada.windows.WindowSelector`. The window counts in
`extract_recording`'s result show how many windows each step kept. Why the choice matters is
discussed in [limitations.md](limitations.md#what-dada-does-not-claim).
