# Background

Why DADA is needed, the methods it builds on, and how it relates to other open-source software.
DADA introduces no new sway metrics: it makes the metrics of posturography computable on raw
accelerometer recordings from daily life, in a form that does not depend on how the sensor was worn.
This page also holds the references for every work cited in the README and the documentation.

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

## Methods DADA builds on

| Work | What it established | What DADA takes | What DADA does differently |
|---|---|---|---|
| Prieto et al. (1996) | Time- and frequency-domain measures of postural steadiness, from force-plate centre-of-pressure recordings of quiet standing | The metric family and the definitions of the spectral statistics (centroid frequency, frequency dispersion, F50, F95) | Computes them on acceleration (in g), not on centre-of-pressure displacement, in any window of a recording |
| Mancini et al. (2012), ISway | The same family computed from a lower-back accelerometer during a quiet-standing test, in a gravity-referenced horizontal frame, after a 3.5 Hz low-pass filter | The 3.5 Hz low-pass of the default `posturography` preset | Needs no test protocol and no known posture: each window's frame comes from its own data. The `gravity_horizontal` preset is the closest DADA setting to a gravity-referenced frame |
| Huang, Ofek & Gilad-Bachrach (2019), and its reference implementation GaitAndBalanceApp | The metrics implemented for depth-camera (Kinect) trajectories in the camera's fixed transverse plane | The 95% ellipse and its circumference term, the Hamming-windowed periodogram and the low-frequency cutoff | A Python library rather than an application. The planar spectrum is the sum of the two per-axis spectra rather than the spectrum of the complex signal x + iz (see below), and the spectral statistics follow Prieto et al. (1996) |
| Meyer et al. (2023, 2024) | Sway metrics from chest- and thigh-worn sensors in free-living standing bouts found by a neural-network activity classifier; each person summarised by the distribution of their window metrics | The person-level summary by distribution (means, SDs and percentiles of the window metrics) | Needs no activity classifier: which windows to use is a pluggable choice (all windows, any movement, a vector-magnitude SD threshold, or gait windows). Works for any sensor placement |
| Albites-Sanabria et al. (2024) | Prieto-type sway measures in real-world standing bouts, found by a finite-state machine, from a single waist-level device worn for a week by older adults | — | As for Meyer et al. |
| Ellsworth et al. (2025) | Centre-of-mass acceleration from a smartphone placed at an arbitrary position during quiet standing, estimated with rigid-body kinematics and an inverted-pendulum model and validated against force-plate centre of pressure | — | Uses no body model and no conversion to centre of mass: the metrics stay on acceleration and are made invariant to the sensor's orientation (not to its placement; see [limitations.md](limitations.md)) |
| Leová et al. (2026) | Frequency analysis of the magnitudes of the 3-D trunk acceleration and orientation vectors from a lower-back sensor during the Romberg test, which separated patients with cerebellar ataxia from controls | — | Keeps the planar posturography metrics, in each window's principal plane. A vector-magnitude spectrum is the simpler orientation-free alternative; DADA computes it as a comparator (`dada.baselines`) |
| Yurtman & Barshan (2017) | A per-window principal-axis (SVD) frame that makes accelerometer features independent of sensor orientation, up to the signs and handedness of the axes | The per-window principal frame | Applies it to the posturography metrics, and chooses the spectrum so that the sign and handedness of the axes do not matter |
| Mooers (1973); Flamant et al. (2017) | For a two-dimensional signal u + iv, the one-sided spectrum is the total power plus a rotary term that changes sign under a reflection; the total power (the trace of the 2×2 spectral matrix) is invariant | The trace spectrum | — |

### Why the spectrum is the sum of the per-axis spectra

A periodogram of the complex signal x + iz splits the power by the sense of rotation: its positive-
and negative-frequency halves differ by a rotary term that changes sign when one axis is flipped
(Mooers 1973; Flamant et al. 2017). In GaitAndBalanceApp the axes are fixed by the camera, so this
spectrum is well defined. DADA's axes are the principal axes of each window, whose signs and
handedness are arbitrary, so DADA uses the trace of the 2×2 spectral matrix instead: the sum of the
two per-axis periodograms. With this choice every metric, spectral ones included, is unchanged by
any rotation or reflection of the sensor, provided the window's principal axes are well defined
(distinct eigenvalues). The tests check this on random orthogonal transforms.

## Related open-source software

| Package | Language | What it computes | Posturography metrics from raw accelerometry? |
|---|---|---|---|
| scikit-digital-health, SKDH (Adamowicz et al. 2022) | Python | Gait, sit-to-stand, physical activity, sleep and generic signal features from wearable inertial sensors | No |
| GaitPy (Czech & Patel 2019), gaitmap (Küderle et al. 2024), mobgap, KielMAT (Abedinifar et al. 2024) | Python | Gait (KielMAT also physical activity and sit-to-stand detection) | No |
| GGIR (Migueles et al. 2019), pyActigraphy (Hammad et al. 2021) | R, Python | Physical-activity volume, sleep and circadian rhythms | No |
| TSFEL (Barandas et al. 2020) | Python | Generic statistical, temporal and spectral features of each channel | Generic features only |
| mhealthtools (Snyder et al. 2020) | R | Features of mobile-sensor tasks, including a 30-s smartphone balance task; per-axis time and frequency features | Per-axis features of a standing task |
| micromotion | Python | Quantity of motion of people trying to stand still, from motion capture, accelerometers, respiration belts and force plates; posturography measures on a two-dimensional centre-of-pressure or marker path | On position paths in fixed axes, not on raw acceleration |
| Code accompanying Quijoux et al. (2021) | — | Centre-of-pressure posturography variables | Force plate only |
| OpenBalance (Hofstätter et al. 2026) | Python | Standardised processing of centre-of-pressure data from several force-plate formats, sway-area metrics and an outlier excursion ratio | Force plate only |
| GaitAndBalanceApp (Huang et al. 2019) | C# | Sway metrics from Kinect depth-camera trajectories | Depth camera only |

We found no maintained package that computes the posturography metric family from raw triaxial
accelerometer recordings. This is the gap DADA fills. The search (November 2026) covered PyPI,
GitHub, the Journal of Open Source Software and the literature; if we missed a package, please open
an issue.

## References

- Abedinifar M, Welzel J, Hansen C, et al. (2024). KielMAT: Kiel Motion Analysis Toolbox, an
  open-source Python toolbox for analyzing neurological motion data from various recording
  modalities. *J Open Source Softw* 9:6842. doi:10.21105/joss.06842.
- Adamowicz L, Christakis Y, Czech MD, Adamusiak T (2022). SciKit Digital Health: Python package for
  streamlined wearable inertial sensor data processing. *JMIR mHealth uHealth* 10(4):e36762.
  doi:10.2196/36762.
- Albites-Sanabria J, Palumbo P, Helbostad JL, et al. (2024). Real-world balance assessment while
  standing for fall prediction in older adults. *IEEE Trans Biomed Eng* 71(3):1076–1083.
  doi:10.1109/TBME.2023.3326306.
- Barandas M, Folgado D, Fernandes L, et al. (2020). TSFEL: Time Series Feature Extraction Library.
  *SoftwareX* 11:100456. doi:10.1016/j.softx.2020.100456.
- Bissenov A, Zhubi E, Czibere R, et al. (2026). Concurrent validity of wearable inertial sensors for
  postural sway assessment during quiet standing compared with force plates: a systematic review and
  meta-analysis. *Sci Rep* 16. doi:10.1038/s41598-026-63005-0.
- Czech MD, Patel S (2019). GaitPy: an open-source Python package for gait analysis using an
  accelerometer on the lower back. *J Open Source Softw* 4(43):1778. doi:10.21105/joss.01778.
- Ellsworth GJ, Klisch SM, Berg-Johansen B, Ocegueda E (2025). Validation of smartphones in arbitrary
  positions against force plate standard for balance assessment. *Sensors* 25(9):2639.
  doi:10.3390/s25092639.
- Flamant J, Le Bihan N, Chainais P (2017). Spectral analysis of stationary random bivariate signals.
  *IEEE Trans Signal Process* 65(23):6135–6145. doi:10.1109/TSP.2017.2736494.
- Hammad G, Reyt M, Beliy N, et al. (2021). pyActigraphy: open-source Python package for actigraphy
  data visualization and analysis. *PLoS Comput Biol* 17(10):e1009514.
  doi:10.1371/journal.pcbi.1009514.
- Hofstätter O, Bochdansky T, Sabo A, Bäckström M (2026). OpenBalance: an interoperable computational
  framework, progressive 8-stage protocol, and outlier metric for dynamic posturography: a technical
  proof-of-concept. *Computers* 15(10):731. doi:10.3390/computers15100731.
- Huang K, Ofek E, Gilad-Bachrach R (2019). *Measuring sway with markerless depth camera.* Microsoft
  Research Technical Report MSR-TR-2019-22. Code: <https://github.com/microsoft/GaitAndBalanceApp>.
- Küderle A, Ullrich M, Roth N, et al. (2024). Gaitmap: an open ecosystem for IMU-based human gait
  analysis and algorithm benchmarking. *IEEE Open J Eng Med Biol* 5:163–172.
  doi:10.1109/OJEMB.2024.3356791.
- Leová L, Sokol M, Čakrt O, et al. (2026). Assessment of postural instability using frequency analysis
  of 3D movement data measured by an inertial measurement unit. *Acta Polytech* 66(5):587–595.
  doi:10.14311/ap.2026.66.0587.
- Mancini M, Salarian A, Carlson-Kuhta P, et al. (2012). ISway: a sensitive, valid and reliable
  measure of postural control. *J NeuroEng Rehabil* 9:59. doi:10.1186/1743-0003-9-59.
- Meyer BM, Cohen JG, Donahue N, et al. (2023). Chest-based wearables and individualized
  distributions for assessing postural sway in persons with multiple sclerosis. *IEEE Trans Neural
  Syst Rehabil Eng* 31:2132–2139. doi:10.1109/TNSRE.2023.3267807.
- Meyer BM, Cohen JG, DePetrillo P, et al. (2024). Assessing free-living postural sway in persons
  with multiple sclerosis. *IEEE Trans Neural Syst Rehabil Eng* 32:967–973.
  doi:10.1109/TNSRE.2024.3366903.
- Meyer BM, Agarwal N, Machado Gamboa K, et al. (2024). Beyond prescribed activities: examining
  passive postural sway and gait data in patients with multiple sclerosis. *medRxiv* (preprint).
  doi:10.1101/2024.11.05.24316692.
- micromotion: <https://github.com/fourMs/micromotion>, doi:10.5281/zenodo.21953120.
- Migueles JH, Rowlands AV, Huber F, Sabia S, van Hees VT (2019). GGIR: a research community-driven
  open source R package for generating physical activity and sleep outcomes from multi-day raw
  accelerometer data. *J Meas Phys Behav* 2(3):188–196. doi:10.1123/jmpb.2018-0063.
- mobgap: <https://github.com/mobilise-d/mobgap>.
- Mooers CNK (1973). A technique for the cross spectrum analysis of pairs of complex-valued time
  series, with emphasis on properties of polarized components and rotational invariants. *Deep-Sea
  Res* 20(12):1129–1141. doi:10.1016/0011-7471(73)90027-2.
- Prieto TE, Myklebust JB, Hoffmann RG, Lovett EG, Myklebust BM (1996). Measures of postural
  steadiness: differences between healthy young and elderly adults. *IEEE Trans Biomed Eng*
  43(9):956–966. doi:10.1109/10.532130.
- Prisco G, Pisani N, Romano M, et al. (2026). Validity of wearable inertial sensors for postural sway
  analysis: a systematic review. *Diagnostics* 16:2101. doi:10.3390/diagnostics16132101.
- Quijoux F, Nicolaï A, Chairi I, et al. (2021). A review of center of pressure (COP) variables to
  quantify standing balance in elderly people: algorithms and open-access code. *Physiol Rep*
  9:e15067. doi:10.14814/phy2.15067.
- Snyder P, Tummalacherla M, Perumal T, Omberg L (2020). mhealthtools: a modular R package for
  extracting features from mobile and wearable sensor data. *J Open Source Softw* 5(47):2106.
  doi:10.21105/joss.02106.
- Yurtman A, Barshan B (2017). Activity recognition invariant to sensor orientation with wearable
  motion sensors. *Sensors* 17(8):1838. doi:10.3390/s17081838.
