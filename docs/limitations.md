# Limitations and planned work

What DADA does not claim, what the current release reads, its known limitations, and what is
planned. Planned items will be tracked as GitHub issues. Contributions are welcome; see
[CONTRIBUTING.md](../CONTRIBUTING.md).

## What DADA does not claim

- DADA computes features. It does not classify activities, and it makes no claim that a metric
  measures balance or any clinical construct outside the setting in which that metric was
  validated.
- The metrics are computed on acceleration (in g), not on centre-of-pressure displacement.
- In daily life a window may contain posture changes, walking or other movement. Meyer et al. (2024)
  found that sway metrics from all free-living standing bouts did not identify fallers until a
  further, person-specific selection of the bouts, so the choice of windows matters. DADA leaves it
  to the user and reports how many windows each step kept (see the
  [usage guide](usage.md#choosing-windows); references in [background.md](background.md#references)).

## Input formats

**Only one input format is supported for now:** the ActiGraph raw-data CSV export (`.csv` or
`.csv.gz`). That is a text preamble, an optional column-header row, then X, Y and Z in g, with no
timestamp column (`dada.io.ActiGraphCsvLoader`).

Other formats will be added through pull requests when a user needs them. Candidates are ActiGraph
`.gt3x`, Axivity `.cwa`, GENEActiv `.bin`, and generic CSV or Parquet with a timestamp column or
other units. A new format is a `dada.io.RecordingLoader` subclass that returns a `Recording`: an
(N, 3) array in g, the sampling rate, a participant ID and an optional start time. It can live in
DADA or in another package, through the `dada.loaders` entry point (see
[CONTRIBUTING.md](../CONTRIBUTING.md)). Data already in memory can be wrapped as a `Recording`
directly.

## Configuration and command line (planned for 1.2)

- A YAML configuration file that sets every stage: input, preprocessing, window selection, plane,
  filter, spectrum, spectral statistics, features and person-level summary.
- A `dada extract` command that runs on a file, a folder or a glob.
- Optional preprocessing stages, all **off by default**:
  - unit conversion (mg, m/s² → g);
  - resampling;
  - gravity or posture removal;
  - non-wear detection;
  - valid-day rules;
  - further window-selection rules (e.g. a stationarity rule; see below).

## Method limitations

1. **Posture change within a window.** A change of posture inside a window, such as sitting down,
   moves gravity between the axes. That change dominates the amplitude and spectral metrics (a 70°
   change raises RMS by more than an order of magnitude). Neither the PCA plane nor the
   gravity-horizontal plane, whose gravity estimate is the window mean, removes it.
   `SwayFeatureExtractor.posture_removed()` reduces it. A selector that drops windows whose gravity
   direction moves by more than a set angle is planned.
2. **The PCA plane is not the transverse plane.** The default plane is the plane of largest
   movement in each window. During walking it contains the vertical axis, whereas posturography
   analyses the horizontal plane. `SwayFeatureExtractor.gravity_horizontal()` gives the
   gravity-aligned horizontal plane.
3. **Windows near the sensor's resolution.** In windows whose movement is only a few quantisation
   steps, the spectral metrics describe the filter and sensor noise rather than body movement.
   Windows with no change at all already return NaN. An optional noise-floor rule is planned.
4. **Low-frequency band.** Spectral metrics use all bins from 0.05 Hz, so slow drift is included.
   Prieto et al. (1996) use 0.15–5 Hz after detrending. An option is planned.
5. **Degenerate planes.** The plane metrics are invariant to sensor orientation only when the
   window's second and third eigenvalues differ. `MedianX_MAD` and `MedianZ_MAD` additionally need
   distinct first and second eigenvalues. Near-isotropic windows make them unstable.
6. **Sensor placement.** The metrics are invariant to sensor *orientation*, not to sensor *site*.
   Hip, lower-back and wrist recordings give different values, and validity at each site has not
   been established.
7. **Spectral estimator.** Each window's spectrum is a single Hamming-windowed periodogram. A Welch
   estimate (lower variance, coarser resolution) is planned as an option.
8. **No walking-bout detection or cadence measures.** `GaitWindowSelector` keeps walking-like
   windows, but there is no bout detector.
