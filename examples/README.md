# Examples

Notebooks that show how to use DADA, run on synthetic example data.

| Notebook | What it shows |
|---|---|
| [`01_quickstart.ipynb`](01_quickstart.ipynb) | One recording from file to features: the input format, loading, window selection, the 17 metrics and the 136 person-level features, what the extractor computes inside a window, orientation invariance and the presets |
| [`02_many_recordings.ipynb`](02_many_recordings.ipynb) | A folder of recordings into one cohort table: a loop, a process pool across files, and one long recording split across processes |

The notebooks are stored with their outputs, so they can be read on GitHub without running them.
Every pull request runs them from top to bottom in CI.

## Running them

```bash
git clone https://github.com/TAU-MLwell/dada.git
cd dada
pip install -e ".[examples]"   # DADA plus matplotlib and JupyterLab
jupyter lab examples/
```

Run the notebooks from this folder: they read `data/` and write to `output/`, which is git-ignored.
Each one takes well under a minute.

## Files

- `data/`: four synthetic recordings in the ActiGraph raw-data CSV format and their activity
  schedules. **They are not data from any person**; see [`data/README.md`](data/README.md) for how
  they were made.
- `make_example_data.py`: rebuilds `data/`.
- `batch_features.py`: the per-file function used by the process pool in `02_many_recordings.ipynb`.
  A process pool needs a function it can import, which a notebook cell is not.

## Contributing an example

Examples are welcome, especially on open datasets. Please:
- use synthetic data or openly licensed data, and state the source and licence; never participant data
  that is not already public;
- keep the data small (well under 1 MB per file), or download it in the notebook from a stable
  archive with a checksum;
- keep the notebook fast (under a minute) and run it from top to bottom before committing;
- run `pre-commit` (see [`CONTRIBUTING.md`](../CONTRIBUTING.md)), which strips execution counts and
  environment metadata but keeps the outputs.
