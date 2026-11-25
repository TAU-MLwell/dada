"""DADA: posturography-style sway metrics from raw triaxial accelerometry recorded in daily life.

Quick start::

    from dada import ActiGraphCsvLoader, AnyMovementSelector, extract_recording

    rec = ActiGraphCsvLoader(fs=30.0).load("P001_raw.csv.gz")
    out = extract_recording(rec, selector=AnyMovementSelector(window_s=30.0))
    out.person   # 136 person-level features
    out.windows  # one row per window

See the README for many files and parallel extraction.
"""

from __future__ import annotations

from dada.aggregate import PERCENTILES, DistributionAggregator, WindowAggregator
from dada.errors import ConfigError, DadaError
from dada.extraction import RecordingFeatures, extract_recording
from dada.extractor import (
    COMPACT_FEATURE_NAMES,
    FEATURE_NAMES,
    ExtractorConfig,
    SwayFeatureExtractor,
    SwayFeatures,
)
from dada.io import ActiGraphCsvLoader, Recording, RecordingLoader
from dada.windows import (
    AllWindowsSelector,
    AnyMovementSelector,
    GaitWindowSelector,
    StdThresholdSelector,
    WindowSelector,
)

__version__ = "1.1.1"

__all__ = [
    "COMPACT_FEATURE_NAMES",
    "FEATURE_NAMES",
    "PERCENTILES",
    "ActiGraphCsvLoader",
    "AllWindowsSelector",
    "AnyMovementSelector",
    "ConfigError",
    "DadaError",
    "DistributionAggregator",
    "ExtractorConfig",
    "GaitWindowSelector",
    "Recording",
    "RecordingFeatures",
    "RecordingLoader",
    "StdThresholdSelector",
    "SwayFeatureExtractor",
    "SwayFeatures",
    "WindowAggregator",
    "WindowSelector",
    "__version__",
    "extract_recording",
]
