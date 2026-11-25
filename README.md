# DADA

[![CI](https://github.com/TAU-MLwell/dada/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/TAU-MLwell/dada/actions/workflows/ci.yml)
[![Python 3.11–3.14](https://img.shields.io/badge/python-3.11%E2%80%933.14-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Posturography-style sway metrics from raw accelerometry recorded in daily life.**

DADA takes a raw triaxial accelerometer recording, cuts it into windows (30 s by default) and
computes 17 sway metrics per window: the time- and frequency-domain measures of posturography
(Prieto et al. 1996; Huang et al. 2019). It then summarises each person's windows into one row of
136 person-level features.

![A synthetic hip-worn recording cut into 30-s windows; the sway path of one standing and one walking window in the window's own plane; and the two windows' spectra.](docs/images/dada_overview.png)

*A synthetic example recording, from [`examples/01_quickstart.ipynb`](examples/01_quickstart.ipynb).*

## Why DADA

Sway metrics are well established in the laboratory, on force plates and in short standing tests
with a body-worn sensor. Balance problems, however, play out in daily life: in older adults, sway
measured during a week of real-world standing predicted falls better than a laboratory balance test
(Albites-Sanabria et al. 2024). Wearable studies already record days of raw acceleration per
person, but we found no open software that computes these metrics on such recordings, where the
sensor is not calibrated, the posture is unknown and each person contributes thousands of windows.
DADA fills that gap. It introduces no new metrics. [docs/background.md](docs/background.md) sets out the need,
the methods DADA builds on and how it compares with other packages.

## Highlights

- **From raw files to a cohort table.** Load, window, select, compute 17 metrics per window, and
  summarise each person by the distribution of their window metrics.
- **Independent of how the sensor is worn.** Each window is analysed in its own principal plane,
  and every metric, spectral ones included, is unchanged by any rotation or reflection of the
  sensor. No calibration and no assumed posture.
- **Every processing choice is explicit.** The plane, filter, spectrum, window selection and
  person-level summary are interchangeable components, with named presets for common conventions.
  A configuration converts to and from plain data, so a study can state exactly how its metrics
  were computed.
- **Extensible without forking.** New input formats, filters or other components can live in your
  own package and register through entry points.
- **Scales to cohorts.** About one second per recorded day on one core, with parallel runs across
  recordings or across the windows of one long recording.
- **Tested.** Known-answer and invariance tests, type hints, and CI on Python 3.11–3.14 that checks
  every result bit for bit against the v1.1.0 release.

## Installation

Python 3.11 or later; the dependencies are NumPy, SciPy and pandas.

```bash
pip install "git+https://github.com/TAU-MLwell/dada.git"
```

Optional extras: `examples` (matplotlib and JupyterLab, for the notebooks) and `parallel`
(`threadpoolctl`), e.g. `pip install "dada-features[examples] @ git+https://github.com/TAU-MLwell/dada.git"`.
For a development setup, see [CONTRIBUTING.md](CONTRIBUTING.md).

## Quickstart

DADA reads ActiGraph raw-data CSV exports (`.csv` or `.csv.gz`, X, Y and Z in g).

```python
from pathlib import Path

import pandas as pd

from dada import ActiGraphCsvLoader, AnyMovementSelector, extract_recording

loader = ActiGraphCsvLoader(fs=30.0)  # the sampling rate of your files

# One recording: person-level features, and one row of metrics per window
out = extract_recording(loader.load("data/P001_raw.csv.gz"), selector=AnyMovementSelector())
print(out.person.head())
print(out.windows.head())

# A cohort: one row per recording
paths = sorted(Path("data").glob("*.csv.gz"))
rows = [extract_recording(loader.load(p), selector=AnyMovementSelector()).row() for p in paths]
pd.DataFrame(rows).set_index("participant").to_csv("dada_features.csv")
```

## Documentation

| Page | What it covers |
|---|---|
| [Usage guide](docs/usage.md) | Input format, one recording, many recordings, parallel runs, choosing windows |
| [Metrics and presets](docs/metrics.md) | The 17 metrics, the person-level summary, the presets, and building your own pipeline |
| [Examples](examples/) | Notebooks on synthetic recordings: a quickstart, and a cohort run in parallel |
| [Background](docs/background.md) | Why DADA is needed, the methods it builds on, related software, references |
| [Limitations](docs/limitations.md) | What DADA does not claim, known limitations, planned work |
| [Changelog](CHANGELOG.md) | Changes in each release |

## Project status

DADA is in beta. Feature names, person-level column names and preset names are kept stable, and
any change to a computed value is listed in the [changelog](CHANGELOG.md). In development: a YAML
configuration file, a command-line interface and optional preprocessing stages, all off by default
(see [docs/limitations.md](docs/limitations.md)).

## Citation

If you use DADA, please cite it. The details are in [CITATION.cff](CITATION.cff), and GitHub's
"Cite this repository" button formats them. Please also cite the methods behind the metrics you
report: [docs/background.md](docs/background.md) gives the full references for these and for every
work cited in this README.

## Contributing

Bug reports, questions and pull requests are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md). This
project follows the [Contributor Covenant](.github/CODE_OF_CONDUCT.md).

## License

MIT; see [LICENSE](LICENSE). Several metric definitions follow Huang et al. (2019), adapted here
from depth-camera trajectories to acceleration (see [docs/background.md](docs/background.md)).
