"""Named components: lookup, specifications, validation and plugins."""

from __future__ import annotations

import pickle
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from dada import ActiGraphCsvLoader, DistributionAggregator, SwayFeatureExtractor
from dada.components import ButterworthLowPass, PCAPlaneProjector, PlaneProjector, SignalFilter
from dada.errors import ConfigError, UnknownComponentError
from dada.registry import Registry, params_of, registries

BUILTINS = {
    "projector": {"pca", "flipped", "gravity_horizontal"},
    "filter": {"identity", "butterworth_lowpass", "butterworth_lowpass_zerophase", "butterworth_highpass_zerophase"},
    "spectrum": {"summed_axis"},
    "spectral_stats": {"published"},
    "aggregator": {"distribution"},
    "loader": {"actigraph_csv"},
}
REQUIRED = {"flipped": {"base": "pca"}}  # parameters without a default


def test_builtin_components():
    found = registries()
    assert set(found) == set(BUILTINS)
    for kind, names in BUILTINS.items():
        assert set(found[kind].builtin_names()) == names, kind
        assert found[kind].group.startswith("dada.")


@pytest.mark.parametrize("kind,name", [(k, n) for k, names in BUILTINS.items() for n in sorted(names)])
def test_every_builtin_round_trips(kind, name):
    registry = registries()[kind]
    obj = registry.build({"type": name, **REQUIRED.get(name, {})})
    spec = obj.to_spec()
    assert spec["type"] == name
    assert registry.build(spec).to_spec() == spec
    assert pickle.loads(pickle.dumps(obj)).to_spec() == spec  # noqa: S301 (process pools pickle components)
    assert repr(obj).startswith(type(obj).__name__)


def test_v11_constructors_and_identity_equality_are_unchanged():
    assert vars(ButterworthLowPass(2, 5.0)) == {"order": 2, "cutoff_hz": 5.0}
    assert DistributionAggregator((5, 95), 1).to_spec() == {"type": "distribution", "percentiles": [5, 95], "ddof": 1}
    a, b = ButterworthLowPass(), ButterworthLowPass()
    assert a != b and len({a, b}) == 2  # identity equality and hashing, as in 1.1
    loader = ActiGraphCsvLoader(30.0, None, r"^(S\d+)-")
    assert loader.id_pattern == r"^(S\d+)-" and loader.participant_id("S07-day1.csv.gz") == "S07"
    assert ActiGraphCsvLoader().participant_id("P01_raw.csv.gz") == "P01"
    with pytest.raises(ValueError, match="positive"):
        ActiGraphCsvLoader(fs=0)


def test_spec_builds_with_parameters_and_converts_types():
    f = SignalFilter.from_spec({"type": "butterworth_lowpass", "cutoff_hz": 5})
    assert isinstance(f, ButterworthLowPass) and f.cutoff_hz == 5.0 and isinstance(f.cutoff_hz, float)
    assert DistributionAggregator.from_spec({"type": "distribution", "percentiles": [10, 90]}).percentiles == (10, 90)
    assert isinstance(PlaneProjector.from_spec("pca"), PCAPlaneProjector)
    loader = ActiGraphCsvLoader.from_spec({"type": "actigraph_csv", "fs": None, "id_pattern": "(P[0-9]+)"})
    assert loader.fs is None and loader.participant_id("xP12_raw.csv") == "P12"


def test_every_problem_is_reported_with_its_path():
    with pytest.raises(ConfigError) as caught:
        spec = {"type": "butterworth_lowpass", "cutof_hz": 5, "order": True, "cutoff_hz": -1}
        SignalFilter.from_spec(spec, path="extraction.signal_filter")
    issues = {i.path: i for i in caught.value.issues}
    assert set(issues) == {
        "extraction.signal_filter.cutof_hz",
        "extraction.signal_filter.order",
        "extraction.signal_filter.cutoff_hz",
    }
    assert issues["extraction.signal_filter.cutof_hz"].suggestion == "cutoff_hz"
    assert issues["extraction.signal_filter.cutof_hz"].allowed == ("order", "cutoff_hz")
    assert "integer" in issues["extraction.signal_filter.order"].message
    assert "greater than 0" in issues["extraction.signal_filter.cutoff_hz"].message
    assert isinstance(caught.value, ValueError)  # 1.1 callers catching ValueError still work


def test_unknown_names_list_the_allowed_ones():
    with pytest.raises(UnknownComponentError) as caught:
        SignalFilter._registry.get("butterworth_lowpas")
    (issue,) = caught.value.issues
    assert issue.suggestion == "butterworth_lowpass" and "identity" in issue.allowed
    with pytest.raises(ConfigError, match="Did you mean butterworth_lowpass"):
        SignalFilter.from_spec("butterworth_lowpas")


def test_nested_components_report_their_own_paths():
    flipped = PlaneProjector.from_spec({"type": "flipped", "base": {"type": "pca", "canonical_signs": False}})
    assert flipped.to_spec() == {"type": "flipped", "base": {"type": "pca", "canonical_signs": False}}
    with pytest.raises(ConfigError) as caught:
        PlaneProjector.from_spec({"type": "flipped", "base": {"type": "pca", "canonical_sign": False}}, path="p")
    assert [i.path for i in caught.value.issues] == ["p.base.canonical_sign"]
    with pytest.raises(ConfigError, match="flipped needs this parameter"):
        PlaneProjector.from_spec({"type": "flipped"})


@pytest.mark.parametrize(
    "spec,fragment",
    [
        ({"type": "butterworth_lowpass", "order": 4.0}, "integer"),
        ({"type": "butterworth_lowpass", "cutoff_hz": "3.5"}, "number"),
        ({"type": "butterworth_lowpass", "cutoff_hz": None}, "null"),
        ({"cutoff_hz": 3.5}, "needs a 'type'"),
        (["butterworth_lowpass"], "expected a filter name"),
    ],
)
def test_wrong_types_are_rejected(spec, fragment):
    with pytest.raises(ConfigError, match=fragment):
        SignalFilter.from_spec(spec)


def test_a_component_of_another_stage_is_rejected():
    with pytest.raises(ConfigError, match="unknown filter 'pca'"):
        SignalFilter.from_spec("pca")


def test_check_fs():
    assert ButterworthLowPass(cutoff_hz=20.0).check_fs(30.0) == (
        "cutoff_hz 20 Hz must be below half the sampling rate (15 Hz)"
    )
    assert ButterworthLowPass(cutoff_hz=20.0).check_fs(100.0) is None
    assert PCAPlaneProjector().check_fs(30.0) is None


def test_an_unregistered_subclass_has_no_spec():
    class Custom(ButterworthLowPass):
        pass

    with pytest.raises(ValueError, match="not a registered filter"):
        Custom().to_spec()
    # ... but it still runs, as any subclass did in 1.1
    w = np.random.default_rng(0).standard_normal((300, 3))
    SwayFeatureExtractor.variant(PCAPlaneProjector(), Custom()).extract(w, fs=30.0)


# ---------------------------------------------------------------- plugins

PLUGIN_SOURCE = textwrap.dedent(
    """
    from __future__ import annotations

    from dataclasses import dataclass

    import numpy as np

    from dada.components import SignalFilter
    from dada.registry import param


    @dataclass(eq=False)
    class Gain(SignalFilter):
        factor: float = param(2.0, doc="gain", gt=0)

        def apply(self, x, fs):
            return np.asarray(x, float) * self.factor


    class PlainGain(SignalFilter):
        def __init__(self, factor: float = 2.0) -> None:
            self.factor = factor

        def apply(self, x, fs):
            return np.asarray(x, float) * self.factor


    class NotAFilter:
        pass
    """
)


@pytest.fixture
def install_plugin(tmp_path, monkeypatch):
    """Install a fake distribution: a module plus a ``*.dist-info`` with entry points."""
    modules = []

    def install(dist: str, entries: dict[str, str], group: str, module: str = "fake_dada_plugin") -> None:
        root = tmp_path / dist
        root.mkdir()
        (root / f"{module}.py").write_text(PLUGIN_SOURCE)
        info = root / f"{dist.replace('-', '_')}-1.0.dist-info"  # the name before the first "-" is the distribution
        info.mkdir()
        (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {dist}\nVersion: 1.0\n")
        lines = "".join(f"{name} = {module}:{target}\n" for name, target in entries.items())
        (info / "entry_points.txt").write_text(f"[{group}]\n{lines}")
        monkeypatch.syspath_prepend(str(root))
        modules.append(module)

    yield install
    for module in modules:
        sys.modules.pop(module, None)


@pytest.fixture
def filters(monkeypatch) -> Registry:
    """The real filter registry, with its plugin state reset for this test."""
    registry = SignalFilter._registry
    monkeypatch.setattr(registry, "_plugins", {})
    monkeypatch.setattr(registry, "_warned", set())
    return registry


def _fresh_registry(group: str) -> Registry:
    """A filter registry with its own entry-point group, so tests do not share plugin state."""
    registry = Registry("filter", SignalFilter, group)
    for name in SignalFilter._registry.builtin_names():
        registry.add(name, SignalFilter._registry.get(name))
    return registry


def test_plugins_are_listed_without_importing_them(install_plugin, filters):
    install_plugin("dada-gain", {"gain": "Gain"}, "dada.filters")
    assert filters.plugin_names() == ("gain",) and "gain" in filters.names()
    assert "fake_dada_plugin" not in sys.modules
    f = SignalFilter.from_spec({"type": "gain", "factor": 3})
    assert f.apply(np.ones(2), 30.0).tolist() == [3.0, 3.0]
    assert f.to_spec() == {"type": "gain", "factor": 3.0}
    assert filters.origin("gain") == "dada-gain 1.0" and filters.origin("identity") == "dada"


def test_a_plugin_built_in_python_has_a_spec(install_plugin, filters):
    install_plugin("dada-gain", {"gain": "Gain"}, "dada.filters")
    from fake_dada_plugin import Gain

    assert Gain(factor=5.0).to_spec() == {"type": "gain", "factor": 5.0}


def test_a_plain_class_plugin_works(install_plugin):
    install_plugin("dada-plain", {"plain_gain": "PlainGain"}, "dada.test_filters_b")
    registry = _fresh_registry("dada.test_filters_b")
    cls = registry.get("plain_gain")
    assert [(p.name, p.annotation, p.default) for p in params_of(cls)] == [("factor", float, 2.0)]
    assert registry.build({"type": "plain_gain", "factor": 4}).factor == 4.0


def test_a_plugin_of_the_wrong_kind_is_rejected(install_plugin):
    install_plugin("dada-bad", {"bad": "NotAFilter"}, "dada.test_filters_c")
    with pytest.raises(ConfigError, match=r"dada-bad 1\.0.*not a subclass of SignalFilter"):
        _fresh_registry("dada.test_filters_c").get("bad")


def test_two_plugins_with_one_name_are_an_error(install_plugin):
    install_plugin("dada-one", {"gain": "Gain"}, "dada.test_filters_d", module="fake_plugin_one")
    install_plugin("dada-two", {"gain": "Gain"}, "dada.test_filters_d", module="fake_plugin_two")
    with pytest.raises(ConfigError, match=r"several plugins: dada-(one|two) 1\.0, dada-(one|two) 1\.0"):
        _fresh_registry("dada.test_filters_d").get("gain")


def test_a_builtin_name_wins_over_a_plugin_with_a_warning(install_plugin, filters):
    install_plugin("dada-shadow", {"identity": "Gain"}, "dada.filters")
    with pytest.warns(UserWarning, match="dada-shadow 1.0 also provides filter 'identity'"):
        cls = filters.get("identity")
    assert cls.__module__ == "dada.components"
    assert filters.plugin_names() == ()


def test_registry_rejects_duplicates_and_foreign_classes():
    registry = _fresh_registry("dada.test_filters_f")
    with pytest.raises(ValueError, match="already registered"):
        registry.add("identity", ButterworthLowPass)
    with pytest.raises(TypeError, match="not a subclass"):
        registry.add("pca", PCAPlaneProjector)  # type: ignore[arg-type]


def test_the_example_data_loader_spec(tmp_path: Path):
    loader = ActiGraphCsvLoader.from_spec({"type": "actigraph_csv"})
    assert loader.suffixes == (".csv", ".csv.gz")
    assert loader.to_spec() == {"type": "actigraph_csv", "fs": None, "preamble_lines": None, "id_pattern": None}
