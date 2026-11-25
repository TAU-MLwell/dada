# Metrics and presets

What DADA computes in each window, how it summarises a person, and how to choose or build the
processing. Every example on this page runs as written in the test suite.

## Per-window metrics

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
  0.05 Hz are dropped. Why the sum, and not the spectrum of x + iz, is explained in
  [background.md](background.md#why-the-spectrum-is-the-sum-of-the-per-axis-spectra).
- **Compact set:** `SwayFeatures.compact()` gives 8 metrics that are not algebraically derivable
  from one another: `RMS`, `PathRate`, `Anisotropy`, `OutOfPlaneShare`, `F50`, `F95`,
  `CentroidFrequency` and `FrequencyDispersion`. Pass it to
  `DistributionAggregator().aggregate_features(windows, compact=True)` for 64 person-level
  features.
- **Person-level columns:** for each metric, `{metric}_means` and `{metric}_stds`, then
  `{metric}_percentile_{p}` for p = 5, 15, 50, 85, 95 and 99. This distribution summary follows
  Meyer et al. (2023).

The feature catalogue holds the same information in code, for every feature: definition, unit,
family, the orientation changes that leave it unchanged, and the published definitions it follows.

```python
from dada.catalogue import FEATURES

f95 = FEATURES["F95"]
print(f95.unit, f95.family, f95.invariance, f95.definition)
```

## Presets

| Preset | Plane | Low-pass | Use |
|---|---|---|---|
| `posturography` (**default**) | PCA | causal 4th-order Butterworth, 3.5 Hz | the posturography convention (Mancini et al. 2012) |
| `primary` | PCA | zero-phase, 10 Hz | keeps gait harmonics; more sensor noise |
| `posture_removed` | PCA, after a 0.3 Hz high-pass on each axis | zero-phase, 10 Hz | removes slow orientation change |
| `gravity_horizontal` | horizontal plane (gravity from the window mean) | zero-phase, 3.5 Hz | the transverse plane of accelerometer posturography |

Each preset is a class method (`SwayFeatureExtractor.posturography()`, ...) and can also be built by
name, with its arguments. Its configuration converts to and from plain data, which is what a
configuration file will hold:

```python
from dada import ActiGraphCsvLoader, AnyMovementSelector, ExtractorConfig, SwayFeatureExtractor, extract_recording

walking = SwayFeatureExtractor.from_preset("primary", cutoff_hz=8.0)
spec = walking.config.to_spec()  # plain dicts and numbers
same = SwayFeatureExtractor(ExtractorConfig.from_spec(spec))

rec = ActiGraphCsvLoader(fs=30.0).load("data/P001_raw.csv.gz")
out = extract_recording(rec, extractor=walking, selector=AnyMovementSelector())
```

## Building your own

Any other combination can be built from the components:

```python
from dada.components import GravityHorizontalProjector, SignalFilter, ZeroPhaseButterworthLowPass

custom = SwayFeatureExtractor.variant(GravityHorizontalProjector(), ZeroPhaseButterworthLowPass(cutoff_hz=5.0))
out = extract_recording(rec, extractor=custom, selector=AnyMovementSelector())

# Every component also has a name, and can be built from a specification:
lowpass = SignalFilter.from_spec({"type": "butterworth_lowpass", "cutoff_hz": 5.0})
```

Each stage is an abstract base class in `dada.components`: `PlaneProjector`, `SignalFilter`,
`SpectrumEstimator` and `SpectralStatistics`. A new variant is a subclass passed through
`ExtractorConfig`. The same holds for window selection (`dada.windows.WindowSelector`, see the
[usage guide](usage.md#choosing-windows)) and the person-level summary
(`dada.aggregate.WindowAggregator`). A specification is checked as a whole: an unknown name, a
missing parameter or an out-of-range value raises `dada.ConfigError`, which lists every problem with
the allowed values and the closest match.

A component can also live in your own package and be registered through an entry point, without
changes to DADA; see [CONTRIBUTING.md](../CONTRIBUTING.md#pull-requests).
