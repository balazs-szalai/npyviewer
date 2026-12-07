"""Open files ("datasets") and helpers for finding them."""

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .heatmap_core import register_rows

NUMPY_SUFFIXES = (".npy", ".npz")


@dataclass(eq=False)
class Dataset:
    path: Path
    data: Any
    size_bytes: int
    enabled: bool = True   # included in the figure
    pickled: bool = False  # loaded with allow_pickle=True
    label_override: str = ""  # set when the file name alone is ambiguous
    cache: dict = field(default_factory=dict, repr=False)  # computed variables (evaluation.py)
    cache_previous: set = field(default_factory=set, repr=False)

    @property
    def label(self) -> str:
        return self.label_override or self.path.stem


def _natural(text: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", text)]


def natural_key(path: Path):
    """Sort 'run_2' before 'run_10'."""
    return _natural(path.name)


def numpy_files_in(folder, recursive: bool = False) -> list[Path]:
    """.npy / .npz files in a folder (and its subfolders), sorted naturally.

    Hidden folders (.venv, .git, ...) and __pycache__ are skipped.
    """
    folder = Path(folder)
    if not recursive:
        files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in NUMPY_SUFFIXES]
        return sorted(files, key=natural_key)
    found = []
    for root, dirs, names in os.walk(folder):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d != "__pycache__"]
        found += [Path(root) / n for n in names if Path(n).suffix.lower() in NUMPY_SUFFIXES]
    return sorted(found, key=lambda p: [_natural(part) for part in p.relative_to(folder).parts])


def unique_labels(paths: list[Path]) -> list[str]:
    """File stems if they are all different; otherwise every label is the path
    relative to the common folder (without suffix), so they read consistently.

    [A/run_0.npy, B/run_0.npy, top.npy] → ["A/run_0", "B/run_0", "top"]
    """
    stems = [p.stem for p in paths]
    if len(set(stems)) == len(stems):
        return stems
    try:
        common = Path(os.path.commonpath([str(p.parent) for p in paths]))
        labels = [p.relative_to(common).with_suffix("").as_posix() for p in paths]
        if len(set(labels)) == len(labels):
            return labels
    except ValueError:  # e.g. files on different drives
        pass
    return [p.with_suffix("").as_posix() for p in paths]


# ------------------------------------------------------------ consolidation ---
def _numeric_leaves(obj, path=()):
    """(path, parent, key, array) for every plain numeric array in nested dicts."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if type(v) is np.ndarray:
                if v.dtype.kind in "biufc" and v.size:
                    yield path + (k,), obj, k, v
            elif isinstance(v, dict):
                yield from _numeric_leaves(v, path + (k,))


def consolidate(datasets, min_files: int = 2, max_bytes: int = 16_000_000, cancelled=None) -> int:
    """Store same-shaped arrays of many files together, one row per file.

    An array found under the same key path with the same shape and dtype in
    several files is copied into one array with an extra first axis, and each
    file keeps a view of its row - same values, same memory (the originals are
    freed). Computations over all files (stacked expressions, averages) can then
    use the rows without copying them together first.

    Memory-mapped arrays (a subclass) and arrays above max_bytes are left alone.
    Returns the number of arrays that were stacked.
    """
    groups: dict[tuple, list] = {}
    for ds in datasets:
        data = ds.data
        if type(data) is np.ndarray:
            if data.dtype.kind in "biufc" and data.size and data.nbytes <= max_bytes:
                groups.setdefault(((), data.shape, data.dtype.str), []).append((ds, None, None, data))
            continue
        for path, parent, key, arr in _numeric_leaves(data):
            if arr.nbytes <= max_bytes:
                groups.setdefault((path, arr.shape, arr.dtype.str), []).append((ds, parent, key, arr))
    stacked = 0
    for (_path, shape, dtype), members in groups.items():
        if len(members) < min_files:
            continue
        if cancelled is not None and cancelled():
            break
        block = np.empty((len(members),) + shape, dtype=np.dtype(dtype))
        rows = []
        for row, (ds, parent, key, arr) in enumerate(members):
            block[row] = arr
            view = block[row]
            rows.append(view)
            if parent is None:
                ds.data = view
            else:
                parent[key] = view
        register_rows(block, rows)
        stacked += len(members)
    return stacked
