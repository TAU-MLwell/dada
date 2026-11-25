"""Named presets of the per-window extractor, as data.

A preset is the specification of an ``ExtractorConfig``: which plane, filters, spectrum and spectral
statistics to use, as plain data (see ``dada.registry``). The ``SwayFeatureExtractor`` class methods
(``posturography()``, ``primary()``, ...) and ``SwayFeatureExtractor.from_preset`` build from these
same specifications, so a preset is defined in exactly one place.

Each preset names the keyword arguments its class method accepts, and the parameter each one sets.
"""

from __future__ import annotations

import copy
import difflib
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from dada.errors import ConfigError, ConfigIssue

POSTUROGRAPHY_CUTOFF_HZ = 3.5  # standing-sway low-pass (Mancini et al. 2012; Huang et al. 2019)
PRIMARY_CUTOFF_HZ = 10.0  # keeps gait harmonics at 30 Hz sampling
POSTURE_HIGHPASS_HZ = 0.3
LOW_FREQ_CUTOFF_HZ = 0.05  # spectral bins below this are dropped

DEFAULT_PRESET = "posturography"


@dataclass(frozen=True)
class Preset:
    """A named ``ExtractorConfig`` specification.

    Attributes:
        name: The preset's name.
        summary: One line on what it is for.
        spec: The ``ExtractorConfig`` specification (see ``ExtractorConfig.from_spec``).
        arguments: The keyword arguments of the preset's class method, each mapped to the dotted
            path of the parameter it sets in ``spec``, e.g. ``{"cutoff_hz": "signal_filter.cutoff_hz"}``.
    """

    name: str
    summary: str
    spec: Mapping[str, Any]
    arguments: Mapping[str, str]

    def spec_with(self, **arguments: Any) -> dict[str, Any]:
        """A copy of ``spec`` with the given arguments applied.

        Raises:
            ConfigError: for an argument the preset does not take.
        """
        unknown = [k for k in arguments if k not in self.arguments]
        if unknown:
            raise ConfigError(
                [
                    ConfigIssue("", f"preset {self.name!r} takes no argument {k!r}", tuple(self.arguments) or ("none",))
                    for k in unknown
                ]
            )
        spec = copy.deepcopy(_plain_dict(self.spec))
        for key, value in arguments.items():
            *parents, leaf = self.arguments[key].split(".")
            node = spec
            for part in parents:
                node = node[part]
            node[leaf] = value
        return spec


def _plain_dict(mapping: Mapping[str, Any]) -> dict[str, Any]:
    return {k: _plain_dict(v) if isinstance(v, Mapping) else v for k, v in mapping.items()}


def _frozen(mapping: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType({k: _frozen(v) if isinstance(v, Mapping) else v for k, v in mapping.items()})


_INVARIANT_SPECTRUM = {
    "spectrum": {"type": "summed_axis"},
    "spectral_stats": {"type": "published"},
    "low_freq_cutoff_hz": LOW_FREQ_CUTOFF_HZ,
}


def _preset(name: str, summary: str, spec: dict[str, Any], arguments: dict[str, str]) -> Preset:
    return Preset(name, summary, _frozen({**spec, **_INVARIANT_SPECTRUM}), MappingProxyType(arguments))


PRESETS: Mapping[str, Preset] = MappingProxyType(
    {
        p.name: p
        for p in (
            _preset(
                "posturography",
                "PCA plane; causal 4th-order Butterworth low-pass at 3.5 Hz, the posturography convention "
                "(Mancini et al. 2012; Huang et al. 2019). The default.",
                {
                    "projector": {"type": "pca", "canonical_signs": True},
                    "signal_filter": {"type": "butterworth_lowpass", "order": 4, "cutoff_hz": POSTUROGRAPHY_CUTOFF_HZ},
                    "prefilter": None,
                },
                {"cutoff_hz": "signal_filter.cutoff_hz"},
            ),
            _preset(
                "primary",
                "PCA plane; zero-phase 4th-order Butterworth low-pass at 10 Hz, which keeps gait harmonics "
                "and lets more sensor noise through.",
                {
                    "projector": {"type": "pca", "canonical_signs": True},
                    "signal_filter": {
                        "type": "butterworth_lowpass_zerophase",
                        "order": 4,
                        "cutoff_hz": PRIMARY_CUTOFF_HZ,
                    },
                    "prefilter": None,
                },
                {"cutoff_hz": "signal_filter.cutoff_hz"},
            ),
            _preset(
                "posture_removed",
                "primary, after a zero-phase 0.3 Hz high-pass on each raw axis, which removes slow "
                "orientation change before the plane is fitted.",
                {
                    "projector": {"type": "pca", "canonical_signs": True},
                    "signal_filter": {
                        "type": "butterworth_lowpass_zerophase",
                        "order": 4,
                        "cutoff_hz": PRIMARY_CUTOFF_HZ,
                    },
                    "prefilter": {
                        "type": "butterworth_highpass_zerophase",
                        "order": 4,
                        "cutoff_hz": POSTURE_HIGHPASS_HZ,
                    },
                },
                {"highpass_hz": "prefilter.cutoff_hz", "cutoff_hz": "signal_filter.cutoff_hz"},
            ),
            _preset(
                "gravity_horizontal",
                "Horizontal plane orthogonal to the window-mean gravity, with PCA axes within it; zero-phase "
                "4th-order Butterworth low-pass at 3.5 Hz.",
                {
                    "projector": {"type": "gravity_horizontal", "min_gravity_g": 0.5},
                    "signal_filter": {
                        "type": "butterworth_lowpass_zerophase",
                        "order": 4,
                        "cutoff_hz": POSTUROGRAPHY_CUTOFF_HZ,
                    },
                    "prefilter": None,
                },
                {"cutoff_hz": "signal_filter.cutoff_hz"},
            ),
        )
    }
)


def preset(name: str) -> Preset:
    """The preset called ``name``.

    Raises:
        ConfigError: for an unknown name, listing the presets and the closest match.
    """
    try:
        return PRESETS[name]
    except KeyError:
        close = difflib.get_close_matches(str(name), list(PRESETS), n=1)
        raise ConfigError(
            [ConfigIssue("", f"unknown preset {name!r}", tuple(PRESETS), close[0] if close else None)]
        ) from None
