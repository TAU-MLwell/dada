# DADA

**Posturography-style sway metrics from raw accelerometry recorded in daily life.**

DADA takes a raw triaxial accelerometer recording, cuts it into windows (30 s by default) and
computes 17 sway metrics per window. These are the time- and frequency-domain measures of
posturography (Prieto et al. 1996; Huang et al. 2019). It then summarises each metric across a
person's windows into one row of 136 person-level features.

![A synthetic hip-worn recording cut into 30-s windows; the sway path of one standing and one walking window in the window's own plane; and the two windows' spectra.](docs/images/dada_overview.png)

*A synthetic example recording, from [`examples/01_quickstart.ipynb`](examples/01_quickstart.ipynb).*

## Why DADA

**The need.** Posturography quantifies balance with a well-established family of sway metrics
(Prieto et al. 1996). They are measured on a force plate or, more recently, with a body-worn
accelerometer during a short standing test (Mancini et al. 2012). Balance problems, however, play
out in daily life:
- in older adults, sway measured during a week of real-world standing predicted falls better than a
  laboratory balance test (Albites-Sanabria et al. 2024);
- in people with multiple sclerosis, free-living sway was more closely related to patient-reported
  outcomes than sway in a prescribed standing task (Meyer et al., 2024 preprint).

Wearable studies already record days of raw acceleration per person, so the data for daily-life
posturography exist.

**The gap.** What is missing is software that computes these metrics on those recordings.
1. **No open implementation for accelerometry.** Open posturography code works on force-plate
   centre-of-pressure (Quijoux et al. 2021) or camera trajectories (Huang et al. 2019). The open
   wearable toolboxes cover gait, physical activity and sleep, and none computes the posturography
   metrics. Reviews of wearable sway
   measurement report substantial heterogeneity between studies and call for standardised
   signal-processing pipelines (Bissenov et al. 2026; Prisco et al. 2026).
2. **Laboratory assumptions do not hold in daily life.** A standing test assumes a known posture and
   a sensor aligned with the body, or a calibration period, to define its frame. Daily-life studies
   so far first find standing bouts with an activity classifier of their own (Meyer et al. 2024;
   Albites-Sanabria et al. 2024), and the device's orientation on the body is not controlled.
3. **Recordings, not tests.** A test gives one trace. A daily-life recording gives thousands of
   windows per person, which have to be cut, selected and summarised per person, for whole cohorts.

**What DADA provides**, one point per gap:
1. **An open, tested implementation.** It computes 17 posturography metrics on acceleration, with
   definitions that follow the published ones and any differences documented. It introduces no new
   metrics.
2. **No calibration and no assumed posture.** Each window is analysed in its own principal plane,
   and the planar spectrum is the sum of the per-axis spectra. Every metric, spectral ones included,
   is therefore unchanged when the sensor is mounted rotated or flipped (tested on random 3-D
   rotations and reflections).
3. **Whole recordings, from file to cohort table.** Windowing, window selection, person-level
   distribution summaries and parallel processing. Which windows to analyse is a study's choice, so
   the selectors are interchangeable: all windows, windows with any movement, a movement-intensity
   threshold, gait windows, or your own.

Every processing choice is an interchangeable class: the plane, the filter, the spectrum, the window
selection and the person-level summary. Named presets cover common conventions. A study can
therefore state exactly how its metrics were computed, and others can reproduce them or compare
conventions on the same data.

[docs/related_work.md](docs/related_work.md) sets out what DADA takes from each of these works,
what it changes, and how it compares with other open-source packages.

DADA computes features only. It makes no clinical claims, and the metrics are computed on
acceleration (g), not on centre-of-pressure displacement. Known limitations and planned work are in
[docs/limitations.md](docs/limitations.md).

## Installation

Python 3.11 or later. The dependencies are NumPy, SciPy and pandas.

```bash
pip install "git+https://github.com/yarinudi/dada.git"
```

For development (tests and linting):

```bash
git clone https://github.com/yarinudi/dada.git
cd dada
pip install -e ".[dev]"
pytest
```

To run the example notebooks, install the `examples` extra (matplotlib and JupyterLab) as well:
`pip install -e ".[examples]"`.

## Input

DADA currently reads the **ActiGraph raw-data CSV export** (`.csv` or `.csv.gz`). That is a text
preamble followed by X, Y and Z in g, with or without a column-header row, and no timestamp column.
- Give the sampling rate explicitly with `ActiGraphCsvLoader(fs=...)`. Otherwise it is read from
  the header ("... at 30 Hz ..."), and if the header does not state it the loader raises an error
  rather than guess.
- The participant ID is the file-name prefix before the first `_` or `.`, or set it with
  `id_pattern`.

Other formats can be added as a `RecordingLoader` subclass; see [docs/limitations.md](docs/limitations.md).
Data already in memory can be wrapped directly as `Recording(participant, acc, fs)`, with `acc` an
(N, 3) array in g.

## Usage

### One file

```python
from dada import ActiGraphCsvLoader, AnyMovementSelector, extract_recording

loader = ActiGraphCsvLoader(fs=30.0)  # the sampling rate of your files
rec = loader.load("data/P001_raw.csv.gz")
out = extract_recording(rec, selector=AnyMovementSelector(window_s=30.0))

print(out.person.head())  # pandas Series: the 136 person-level features
print(out.windows.head())  # DataFrame: one row per window (start_sample, start_s, 17 metrics)
print(out.row().head())  # participant ID, window counts, then the 136 features
```

**Defaults:**
- `selector=None` uses every complete 30-s window (`AllWindowsSelector`), with no preprocessing.
  Windows in which the device recorded no change at all (identical samples on all three axes) have
  no defined plane or spectrum, so they get NaN and are left out of the person-level summary.
  `AnyMovementSelector` drops them before extraction, and `out.n_windows_*` reports how many
  windows were found, selected and used.
- The per-window metrics use the default `posturography` preset (see [Presets](#presets)).

### Many files

```python
from pathlib import Path

import pandas as pd

paths = sorted(Path("data").glob("*.csv.gz"))
rows = [extract_recording(loader.load(p), selector=AnyMovementSelector()).row() for p in paths]
features = pd.DataFrame(rows).set_index("participant")
features.to_csv("dada_features.csv")
```

### In parallel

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
`OPENBLAS_NUM_THREADS` / `MKL_NUM_THREADS`). This stops each process from also starting its own
BLAS threads.

## Examples

The [`examples/`](examples/) folder has notebooks, stored with their outputs and run by CI on every
pull request:
- [`01_quickstart.ipynb`](examples/01_quickstart.ipynb): one recording from file to features, and
  what the extractor computes inside a window;
- [`02_many_recordings.ipynb`](examples/02_many_recordings.ipynb): many recordings into one cohort
  table, in parallel.

They run on small **synthetic** recordings in the ActiGraph CSV format
([`examples/data/`](examples/data/README.md)), not on data from any person.

## Metrics

Per window, after projecting onto the window's principal plane and low-pass filtering:

| Metric | Definition | Unit |
|---|---|---|
| `MedianX_MAD`, `MedianZ_MAD` | median absolute deviation along the first / second in-plane axis | g |
| `MedianDistance` | median distance from the median point | g |
| `RMS` | root-mean-square distance from the mean | g |
| `Path` | length of the in-plane trajectory, Σ‖a(t+1) − a(t)‖ | g |
| `Area` | area of the 95% confidence ellipse | g² |
| `RangeA`, `RangeB` | major and minor axis of that ellipse | g |
| `MedianFrequency` | Path / (duration × ellipse "circumference"), as in Huang et al. (2019) | Hz |
| `PWR` | power in the retained band, Σ G(f) Δf | g² |
| `F50`, `F95` | lowest frequency below which 50% / 95% of the power lies | Hz |
| `CentroidFrequency` | √(Σ f² G / Σ G) | Hz |
| `FrequencyDispersion` | √(1 − u₁² / (u₀ u₂)), with u_k = Σ f^k G | — |
| `ExplainedVar_PC1..3` | eigenvalues of the 3-D covariance of the unfiltered window | g² |

- **Spectrum:** G(f) is the sum of the two in-plane Hamming-windowed periodograms. Bins below
  0.05 Hz are dropped.
- **Compact set:** `SwayFeatures.compact()` gives 8 metrics that are not algebraically derivable
  from one another: `RMS`, `PathRate`, `Anisotropy`, `OutOfPlaneShare`, `F50`, `F95`,
  `CentroidFrequency` and `FrequencyDispersion`. Pass it to
  `DistributionAggregator().aggregate_features(windows, compact=True)` for 64 person-level
  features.
- **Person-level columns:** for each metric, `{metric}_means` and `{metric}_stds`, then
  `{metric}_percentile_{p}` for p = 5, 15, 50, 85, 95 and 99.

## Presets

| Preset | Plane | Low-pass | Use |
|---|---|---|---|
| `SwayFeatureExtractor.posturography()` (**default**) | PCA | causal 4th-order Butterworth, 3.5 Hz | the posturography convention (Mancini et al. 2012) |
| `SwayFeatureExtractor.primary()` | PCA | zero-phase, 10 Hz | keeps gait harmonics; more sensor noise |
| `SwayFeatureExtractor.posture_removed()` | PCA, after a 0.3 Hz high-pass on each axis | zero-phase, 10 Hz | removes slow orientation change |
| `SwayFeatureExtractor.gravity_horizontal()` | horizontal plane (gravity from the window mean) | zero-phase, 3.5 Hz | the transverse plane of accelerometer posturography |

Any other combination can be built from the components:

```python
from dada import SwayFeatureExtractor
from dada.components import GravityHorizontalProjector, ZeroPhaseButterworthLowPass

custom = SwayFeatureExtractor.variant(GravityHorizontalProjector(), ZeroPhaseButterworthLowPass(cutoff_hz=5.0))
out = extract_recording(rec, extractor=custom, selector=AnyMovementSelector())
```

Each stage is an abstract base class in `dada.components`: `PlaneProjector`, `SignalFilter`,
`SpectrumEstimator` and `SpectralStatistics`. A new variant is a subclass passed through
`ExtractorConfig`. The same holds for window selection (`dada.windows.WindowSelector`:
`AllWindowsSelector`, `AnyMovementSelector`, `StdThresholdSelector`, `GaitWindowSelector`) and the
person-level summary (`dada.aggregate.WindowAggregator`). A YAML configuration file and a
command-line interface are planned (see [docs/limitations.md](docs/limitations.md)).

## Citation

If you use DADA, please cite the software ([CITATION.cff](CITATION.cff)) and the method papers it
builds on:
- Prieto TE et al. (1996), *IEEE Trans Biomed Eng* 43:956–966, doi:10.1109/10.532130.
- Huang K, Ofek E, Gilad-Bachrach R (2019), *Measuring sway with markerless depth camera*,
  Microsoft Research Technical Report.
- Mancini M et al. (2012), *J NeuroEng Rehabil* 9:59, doi:10.1186/1743-0003-9-59.
- Meyer BM et al. (2023), *IEEE Trans Neural Syst Rehabil Eng* 31:2132–2139,
  doi:10.1109/TNSRE.2023.3267807 (the person-level distribution summary).

References for every work cited in this README, and the full comparison with prior methods and
software, are in [docs/related_work.md](docs/related_work.md).

## Contributing and licence

Contributions, bug reports and questions are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md).
DADA is released under the MIT licence ([LICENSE](LICENSE)). Parts of the metric definitions were
adapted from [GaitAndBalanceApp](https://github.com/microsoft/GaitAndBalanceApp), the reference
implementation of Huang et al. (2019).
