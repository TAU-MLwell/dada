# Contributing to DADA

Thank you for your interest. Bug reports, questions, new input formats and method improvements are
all welcome.

## Reporting issues and asking for help

Open a GitHub issue. For a bug, include:
- the DADA version (`python -c "import dada; print(dada.__version__)"`);
- the Python version;
- a minimal example: synthetic data if possible, **never identifiable participant data**;
- the full error message.

Questions about usage are welcome as issues too.

## Development setup

```bash
git clone https://github.com/TAU-MLwell/dada.git
cd dada
pip install -e ".[dev,examples]"
pre-commit install  # ruff, nbstripout and basic file checks on every commit
pytest              # the full test suite, including the examples in the README and docs/
mypy                # type check (configuration in pyproject.toml)
pytest --nbmake examples   # the example notebooks, as CI runs them
```

**Notebooks** in `examples/` are committed with their outputs, so they show their figures on GitHub.
Run a notebook from top to bottom before committing it. The nbstripout hook removes execution counts
and environment metadata but keeps the outputs. Check that no output shows a local path, a user name
or real data.

## Pull requests

- One topic per pull request, with tests. New metrics or stages need a test on a signal with a known
  answer (a pure tone, a known covariance) and, where it applies, an orientation-invariance test.
- Keep the public API stable: the feature names, the person-level column names and the preset
  names. If a change alters any computed value, say so in `CHANGELOG.md`.
- **Numbers do not change by accident.** The CI job `v11-equivalence` runs the v1.1.0 release and
  your branch on the example recordings and fails on any difference, down to the last bit (see
  `tests/reference/v11_reference.py`). A pull request that changes a number on purpose must explain
  why in `CHANGELOG.md`, and the maintainers update the reference.
- The code style is checked by `ruff` (configuration in `ruff.toml`). Docstrings use the Google
  convention.
- Tests and examples must not contain real participant data.

**Adding a component.** Every configurable stage is a registered component: a dataclass subclass of
a stage (`PlaneProjector`, `SignalFilter`, `SpectrumEstimator`, `SpectralStatistics`,
`WindowAggregator`, `RecordingLoader`) whose fields are declared with `dada.registry.param`, so each
has a description, a unit and a valid range. Register it with `@component("name")` above
`@dataclass(eq=False)`. To ship a component in your own package instead, declare it as an entry
point in the stage's group, e.g. `[project.entry-points."dada.filters"]`; see `dada/registry.py`.

**Adding an input format.** Subclass `dada.io.RecordingLoader` and return a `dada.io.Recording`: an
(N, 3) array in g, the sampling rate in Hz, a participant ID, and an optional wall-clock start. Add a
test that writes a small synthetic file in that format. See [docs/limitations.md](docs/limitations.md) for the
formats requested so far.

## Use of AI tools

Parts of the code, tests and documentation were drafted with an AI coding assistant (Claude Code,
Anthropic). Every change is reviewed, tested and maintained by the authors, who make the design
decisions. Contributors who use such tools should say so in their pull request.

## Code of conduct

This project follows the [Contributor Covenant](.github/CODE_OF_CONDUCT.md).
