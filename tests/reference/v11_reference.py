"""Reference outputs on the example recordings, to compare DADA versions value for value.

Three commands, run from the repository root::

    python tests/reference/v11_reference.py compute OUT.npz [--expect-source DIR]
    python tests/reference/v11_reference.py compare A.npz B.npz
    python tests/reference/v11_reference.py golden OUT.json [--expect-source DIR]

``compute`` loads every recording in ``examples/data`` with ``ActiGraphCsvLoader()`` and runs
``extract_recording`` with its defaults and with each named preset. It saves every window table,
person-level row and window count. The CI job ``v11-equivalence`` runs it twice in one environment:
once on the v1.1.0 release (with ``PYTHONPATH`` pointing at a checkout of the release's ``src``) and
once on the current code. ``compare`` then requires the two to be identical: every value, every NaN,
every column name and every count. ``--expect-source`` stops the run if ``dada`` was imported from
anywhere else, so the comparison cannot silently compare the current code with itself.

``golden`` writes the person-level rows and counts to a JSON file. ``golden_v1_1.json``, written from
the v1.1.0 release, is checked by ``test_v11_golden.py`` on every test run.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parents[2] / "examples" / "data"
#: ``None`` is ``extract_recording``'s default extractor; the others are ``SwayFeatureExtractor`` presets.
EXTRACTORS = (None, "posturography", "primary", "posture_removed", "gravity_horizontal")


def recordings(data_dir: Path = DATA_DIR) -> list[Path]:
    """The example recordings, sorted by name."""
    paths = sorted(data_dir.glob("*_raw.csv.gz"))
    if not paths:
        raise FileNotFoundError(f"no *_raw.csv.gz files in {data_dir}")
    return paths


def compute(data_dir: Path = DATA_DIR) -> dict[str, np.ndarray]:
    """Window tables, person rows, column names and counts, keyed ``<participant>/<extractor>/<part>``."""
    from dada import ActiGraphCsvLoader, SwayFeatureExtractor, extract_recording

    out: dict[str, np.ndarray] = {}
    for path in recordings(data_dir):
        rec = ActiGraphCsvLoader().load(path)
        for name in EXTRACTORS:
            if name is None:
                res = extract_recording(rec)
            else:
                res = extract_recording(rec, extractor=getattr(SwayFeatureExtractor, name)())
            key = f"{rec.participant}/{name or 'default'}"
            out[f"{key}/windows"] = res.windows.to_numpy(float)
            out[f"{key}/window_columns"] = np.array(res.windows.columns, dtype=str)
            out[f"{key}/person"] = res.person.to_numpy(float)
            out[f"{key}/person_columns"] = np.array(res.person.index, dtype=str)
            out[f"{key}/counts"] = np.array([res.n_windows_total, res.n_windows_selected, res.n_windows_used])
    return out


def compare(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> list[str]:
    """Every difference between two outputs of ``compute``; an empty list means identical."""
    problems = []
    for key in sorted(a.keys() | b.keys()):
        if key not in a or key not in b:
            problems.append(f"{key}: only in the {'first' if key in a else 'second'} output")
            continue
        x, y = a[key], b[key]
        if x.shape != y.shape:
            problems.append(f"{key}: shape {x.shape} vs {y.shape}")
        elif x.dtype.kind == "f":
            same = (x == y) | (np.isnan(x) & np.isnan(y))
            if not same.all():
                rel = np.abs(x - y)[~same] / np.maximum(np.abs(x[~same]), np.finfo(float).tiny)
                problems.append(f"{key}: {int((~same).sum())} of {x.size} values differ (max relative {rel.max():.3g})")
        elif not np.array_equal(x, y):
            problems.append(f"{key}: {x.tolist()} vs {y.tolist()}")
    return problems


def golden(data_dir: Path = DATA_DIR) -> dict:
    """Person rows (NaN as null) and window counts, in the layout of ``golden_v1_1.json``."""
    import dada

    out = compute(data_dir)
    keys = sorted({k.rsplit("/", 1)[0] for k in out})
    return {
        "dada_version": dada.__version__,
        "person_columns": out[f"{keys[0]}/person_columns"].tolist(),
        "counts": {k: out[f"{k}/counts"].tolist() for k in keys},
        "person": {k: [None if np.isnan(v) else float(v) for v in out[f"{k}/person"]] for k in keys},
    }


def _check_source(expected: Path | None) -> None:
    import dada

    source = Path(dada.__file__).resolve()
    if expected is not None and expected.resolve() not in source.parents:
        sys.exit(f"dada was imported from {source.parent}, not from {expected}")
    print(f"dada {dada.__version__} from {source.parent}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; see the module docstring."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("compute", "golden"):
        p = commands.add_parser(name)
        p.add_argument("out", type=Path)
        p.add_argument("--expect-source", type=Path, help="fail unless dada is imported from this directory")
    p = commands.add_parser("compare")
    p.add_argument("first", type=Path)
    p.add_argument("second", type=Path)
    args = parser.parse_args(argv)

    if args.command == "compare":
        with np.load(args.first) as a, np.load(args.second) as b:
            problems = compare(dict(a), dict(b))
        for line in problems:
            print(line)
        print(f"{'IDENTICAL' if not problems else 'DIFFERENT'}: {args.first.name} vs {args.second.name}")
        return 1 if problems else 0
    _check_source(args.expect_source)
    if args.command == "compute":
        np.savez_compressed(args.out, **compute())
    else:
        args.out.write_text(json.dumps(golden(), indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
