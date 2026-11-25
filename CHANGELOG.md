# Changelog

All notable changes are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project uses [semantic versioning](https://semver.org/).

## [Unreleased]

### Added
- Type information for users' type checkers (PEP 561 `py.typed`). mypy checks the package in CI.
- Minimum dependency versions: NumPy 1.26, SciPy 1.11 and pandas 2.1. A CI job runs the tests with
  exactly these versions. Python 3.14 is added to the test matrix.
- A `parallel` extra (`threadpoolctl`), which keeps each worker process of a parallel extraction
  single-threaded in BLAS.
- Named components (`dada.registry`). Every loader, plane projector, filter, spectrum estimator,
  spectral-statistics class and aggregator is registered under a name (e.g. `pca`,
  `butterworth_lowpass`, `actigraph_csv`). It can be built from a plain specification
  (`SignalFilter.from_spec({"type": "butterworth_lowpass", "cutoff_hz": 5})`) and turned back into one
  (`to_spec()`). Building checks every name, parameter, type and range, and reports all problems
  at once (`dada.ConfigError`, a `ValueError`), with the allowed names and the closest match.
  Constructors, attributes and results are unchanged. This is the basis of the planned YAML
  configuration.
- Plugins: another package can add a component through an entry point (`dada.loaders`,
  `dada.projectors`, `dada.filters`, `dada.spectra`, `dada.spectral_stats`, `dada.aggregators`),
  without changes to DADA.
- `RecordingLoader.participant_id()` (the file-name prefix by default) and
  `RecordingLoader.suffixes`.
- A feature catalogue (`dada.catalogue.FEATURES`). For every per-window feature it gives the
  definition, unit, family (amplitude, frequency, shape or covariance), the orientation changes that
  leave it unchanged, and the published definitions it follows. `FEATURE_NAMES`,
  `COMPACT_FEATURE_NAMES`, `SwayFeatures.to_dict()` and `SwayFeatures.compact()` are now derived from
  it, with unchanged names and values. Tests check each invariance claim, including that the
  axis-dependent features do change under an in-plane rotation. They also check each unit by
  scaling the acceleration. `feature_names()` resolves a selection (`"all"`, `"compact"` or a list of
  names) and suggests the closest name for a typo.
- Presets as data (`dada.presets.PRESETS`). Each of the four presets is one specification, which the
  class methods (`posturography()`, `primary()`, `posture_removed()`, `gravity_horizontal()`) and the
  new `SwayFeatureExtractor.from_preset(name, **arguments)` both build from, with unchanged results.
  `ExtractorConfig.from_spec()` and `to_spec()` convert a configuration to and from plain data, with
  the same checks as the components.

### Changed
- The repository moved to <https://github.com/TAU-MLwell/dada>, and its default branch is now `master`.
- Authors: Yarin Udi, Jeffrey M. Hausdorff and Ran Gilad-Bachrach (`CITATION.cff`, with ORCID iDs).
- Documentation: the README is reorganised around a quickstart, highlights and an index of the
  documentation. The detailed usage moves to `docs/usage.md` (input, one or many recordings, parallel
  runs, choosing windows) and the metric definitions and presets to `docs/metrics.md`. Their examples
  run in the test suite, as the README's do.
- `docs/related_work.md` is now `docs/background.md`: why DADA is needed (moved from the README), the
  methods it builds on, related software and the references. It adds OpenBalance (Hofstätter et al.
  2026), Ellsworth et al. (2025) and Leová et al. (2026). What DADA does not claim moves to
  `docs/limitations.md`.
- The README gains CI, Python and licence badges. Its citation section now points to
  `docs/related_work.md` for the method references instead of repeating them.
- The version number is defined once, in `dada.__version__`, and read from there at build time.
- `ActiGraphCsvLoader.id_pattern` now holds the pattern string, as given, instead of the compiled
  regular expression.
- Documentation layout: `OPEN_ISSUES.md` is now `docs/limitations.md`, and the code of conduct is in
  `.github/`. `THIRD_PARTY_NOTICES.md` is removed: DADA contains no GaitAndBalanceApp code. It adapts
  metric definitions of Huang et al. (2019) from depth-camera trajectories to acceleration, and
  cites that work. The repository root keeps the README, changelog, contributing guide, citation and
  licence.

## [1.1.1] - 2026-11-25

A bug-fix release, with example notebooks and documentation added since 1.1.0.

### Added
- `examples/`: two notebooks (`01_quickstart`, `02_many_recordings`) with figures, four synthetic
  ActiGraph-format recordings and the script that generates them. CI runs the notebooks.
- An overview figure at the top of the README.
- The `examples` extra (`pip install -e ".[examples]"`) and a pre-commit configuration (ruff,
  nbstripout).
- `docs/related_work.md`: what DADA takes from the methods it builds on, what it changes, and how it
  compares with other open-source packages. The README gains a "Why DADA" section, and its citation
  list adds Meyer et al. (2023), the source of the person-level distribution summary.
- A reference test against the v1.1.0 release (`tests/reference/`). A CI job runs v1.1.0 and the
  current code on the example recordings, with the default extractor and every preset, and requires
  identical window tables, person rows and window counts. Every test run also checks the person
  rows against values saved from the release.

### Fixed
- Parallel extraction (`extract_recording(..., workers > 1)`) now gives exactly the same values as
  serial extraction, as documented. In 1.1.0 they differed in the last digits (relative differences
  up to about 1e-13) because the per-window arithmetic depended on how the window was laid out in
  memory. Windows are now put in one memory order before any computation, in
  `SwayFeatureExtractor`, `BaselineExtractor` and `GaitQualityExtractor`. Results for files read
  with `ActiGraphCsvLoader` and processed serially are unchanged, bit for bit. Windows passed in
  from C-ordered arrays built in memory can move in the last digits.

## [1.1.0] - 2026-11-24

First public release.

### Added
- 17 per-window sway metrics (`SwayFeatureExtractor`). They are invariant to sensor orientation:
  each window uses its own principal plane, and the planar spectrum is the sum of the per-axis
  periodograms.
- Spectral statistics as published (Prieto et al. 1996; Huang et al. 2019). `PWR` is reported as a
  power in g².
- Presets: `posturography` (the default), `primary`, `posture_removed` and `gravity_horizontal`.
  `variant()` builds any other plane/filter combination.
- Person-level summary (`DistributionAggregator`): mean, SD and six percentiles of each metric
  (136 features), or 64 features from the 8-metric compact set.
- Window selectors: `AllWindowsSelector`, `AnyMovementSelector`, `StdThresholdSelector`,
  `GaitWindowSelector` and `ExternalWindowSelector`.
- `ActiGraphCsvLoader` for the ActiGraph raw-data CSV export. It detects where the data start, and
  it requires the sampling rate rather than assuming one.
- `extract_recording`, which turns one recording into per-window metrics and a person-level row,
  optionally in parallel across windows.
- Simpler orientation-free comparators (`dada.baselines`) and trunk gait measures
  (`dada.gait_quality`).
- Windows with no recorded change (identical samples on all three axes) return NaN for every
  metric.
