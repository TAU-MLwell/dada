"""Presets as data: one definition shared by the class methods and the specifications."""

from __future__ import annotations

import numpy as np
import pytest

from dada import ConfigError, ExtractorConfig, SwayFeatureExtractor
from dada.components import ButterworthLowPass, PCAPlaneProjector, SummedAxisSpectrum
from dada.presets import DEFAULT_PRESET, PRESETS, preset

FS = 30.0


def _window(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(900) / FS
    dyn = np.column_stack([0.05 * np.sin(2 * np.pi * 1.8 * t), 0.02 * np.sin(2 * np.pi * 0.9 * t), np.zeros(900)])
    return dyn + 0.01 * rng.standard_normal((900, 3)) + np.array([0.1, 0.2, 0.97])


def _bits(ext: SwayFeatureExtractor, window: np.ndarray) -> list[bytes]:
    return [np.float64(v).tobytes() for v in ext.extract(window, fs=FS).to_dict().values()]


def test_the_four_presets():
    assert set(PRESETS) == {"posturography", "primary", "posture_removed", "gravity_horizontal"}
    assert DEFAULT_PRESET == "posturography"
    for name, p in PRESETS.items():
        assert p.name == name and p.summary


@pytest.mark.parametrize("name", list(PRESETS))
def test_class_method_preset_and_spec_agree_exactly(name):
    by_method = getattr(SwayFeatureExtractor, name)()
    by_name = SwayFeatureExtractor.from_preset(name)
    by_spec = SwayFeatureExtractor(ExtractorConfig.from_spec(preset(name).spec_with()))
    spec = by_method.config.to_spec()
    assert spec == by_name.config.to_spec() == by_spec.config.to_spec()
    assert ExtractorConfig.from_spec(spec).to_spec() == spec
    window = _window()
    assert _bits(by_method, window) == _bits(by_name, window) == _bits(by_spec, window)


def test_the_default_extractor_is_the_default_preset():
    assert SwayFeatureExtractor().config.to_spec() == SwayFeatureExtractor.from_preset().config.to_spec()


def test_the_default_preset_is_the_v11_composition():
    """The posturography preset is the composition v1.1 built by hand."""
    v11 = SwayFeatureExtractor(
        ExtractorConfig(
            projector=PCAPlaneProjector(canonical_signs=True),
            signal_filter=ButterworthLowPass(order=4, cutoff_hz=3.5),
            spectrum=SummedAxisSpectrum(),
            spectral_stats=SwayFeatureExtractor().config.spectral_stats,
        )
    )
    assert v11.config.to_spec() == SwayFeatureExtractor.posturography().config.to_spec()


def test_arguments_set_their_parameters():
    cfg = SwayFeatureExtractor.posture_removed(highpass_hz=0.5, cutoff_hz=8).config
    assert cfg.prefilter is not None and cfg.prefilter.cutoff_hz == 0.5
    assert cfg.signal_filter.cutoff_hz == 8.0
    assert SwayFeatureExtractor.from_preset("primary", cutoff_hz=12.0).config.signal_filter.cutoff_hz == 12.0
    assert SwayFeatureExtractor.posturography(np.float64(5.0)).config.signal_filter.cutoff_hz == 5.0


def test_spec_with_does_not_change_the_preset():
    before = preset("posturography").spec_with()
    changed = preset("posturography").spec_with(cutoff_hz=1.0)
    changed["projector"]["canonical_signs"] = False
    assert preset("posturography").spec_with() == before


def test_unknown_presets_and_arguments():
    with pytest.raises(ConfigError, match="Did you mean posturography"):
        SwayFeatureExtractor.from_preset("posturgraphy")
    with pytest.raises(ConfigError, match=r"takes no argument 'highpass_hz'\. Allowed: cutoff_hz"):
        SwayFeatureExtractor.from_preset("primary", highpass_hz=0.5)
    with pytest.raises(ConfigError, match="greater than 0"):
        SwayFeatureExtractor.posturography(cutoff_hz=-1.0)


def test_extractor_config_spec_errors_are_collected():
    with pytest.raises(ConfigError) as caught:
        ExtractorConfig.from_spec(
            {"projector": "pca", "signal_filter": {"type": "butterworth_lowpass", "cutoff_hz": -1}, "low_freq": 0.1},
            path="extraction",
        )
    paths = {i.path for i in caught.value.issues}
    assert paths == {
        "extraction.low_freq",
        "extraction.signal_filter.cutoff_hz",
        "extraction.spectrum",
        "extraction.spectral_stats",
    }
