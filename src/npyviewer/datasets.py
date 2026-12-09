"""Open files ("datasets") and helpers for finding them."""

import itertools
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import shm, stacks
from .heatmap_core import register_rows, rows_view

NUMPY_SUFFIXES = (".npy", ".npz")
_UIDS = itertools.count(1)


@dataclass(eq=False)
class Dataset:
    path: Path
    data: Any
    size_bytes: int
    enabled: bool = True   # included in the figure
    pickled: bool = False  # loaded with allow_pickle=True
    label_override: str = ""  # set when the file name alone is ambiguous
    uid: int = field(default_factory=lambda: next(_UIDS), repr=False)  # unique for this run (ids get reused)

    @property
    def label(self) -> str:
        if self.label_override:
            return self.label_override
        stem = self.__dict__.get("_stem")
        if stem is None:  # Path.stem is slow, and labels are asked for 13 000 files at a time
            stem = self.__dict__["_stem"] = self.path.stem
        return stem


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
        # scandir: the file type comes with the listing (no extra round trip per file on sshfs / rclone mounts)
        with os.scandir(folder) as it:
            files = [Path(e.path) for e in it
                     if e.name.lower().endswith(NUMPY_SUFFIXES) and e.is_file()]
        return sorted(files, key=natural_key)
    found = []
    for root, dirs, names in os.walk(folder):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d != "__pycache__"]
        found += [Path(root) / n for n in names if n.lower().endswith(NUMPY_SUFFIXES)]
    return sorted(found, key=lambda p: [_natural(part) for part in p.relative_to(folder).parts])


def scan_folders(folders, progress=None, cancelled=None) -> list[Path]:
    """All .npy / .npz files in the folders and their subfolders, in one walk per folder
    (listing a remote mount is slow: every folder is read once). progress(found, folder)
    is called now and then; cancelled() -> True stops (what was found so far is returned)."""
    found = []
    for folder in folders:
        folder = Path(folder)
        part = []
        for root, dirs, names in os.walk(folder):
            if cancelled is not None and cancelled():
                break
            dirs[:] = [d for d in dirs if not d.startswith(".") and d != "__pycache__"]
            part += [Path(root) / n for n in names if n.lower().endswith(NUMPY_SUFFIXES)]
            if progress is not None:
                progress(len(found) + len(part), root)
        found += sorted(part, key=lambda p: [_natural(x) for x in p.relative_to(folder).parts])
    return found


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


def consolidate(datasets, min_files: int = 2, max_bytes: int = 16_000_000, cancelled=None,
                progress=None, workers: int = 8) -> int:
    """Store same-shaped arrays of many files together, one row per file.

    An array found under the same key path with the same shape and dtype in
    several files is copied into one array with an extra first axis, and each
    file keeps a view of its row - same values, same memory (the originals are
    freed). Computations over all files (stacked expressions, averages) can then
    use the rows without copying them together first.

    The copying is split over `workers` threads (NumPy copies run outside
    Python's lock). progress(done, total) is called now and then (from a worker
    thread); cancelled() -> True stops early - what is done so far stays valid.
    Memory-mapped arrays (a subclass) and arrays above max_bytes are left alone.
    Returns the number of arrays that were stacked.
    """
    import threading
    from concurrent.futures.thread import ThreadPoolExecutor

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
    work = [(key, members) for key, members in groups.items() if len(members) >= min_files]
    total = sum(len(m) for _, m in work)
    done = [0]
    lock = threading.Lock()

    def copy(block, members, start, rows):
        for row in range(start, start + len(rows)):
            ds, parent, key, arr = members[row]
            members[row] = (ds, None, None, None)  # our last reference to the original ...
            block[row] = arr
            view = block[row]
            rows[row - start] = view
            if parent is None:
                ds.data = view
            else:
                parent[key] = view
            del arr  # ... so it is freed right now, not all at once at the end (memory stays ~1x)
        with lock:
            done[0] += len(rows)
            n = done[0]
        if progress is not None:
            progress(n, total)

    stacked = 0
    with ThreadPoolExecutor(max_workers=max(1, workers), thread_name_prefix="npystack") as pool:
        for (path, shape, dtype), members in work:
            if cancelled is not None and cancelled():
                break
            arrays = [m[3] for m in members]
            base = arrays[0].base
            if isinstance(base, np.ndarray) and base.shape[0] == len(arrays) and rows_view(arrays) is not None:
                # already one stack (loaded by the helper processes, procload.py): just remember it
                register_rows(base, arrays)
                stacks.register(("file", path), [m[0] for m in members], base)
                stacked += len(members)
                with lock:
                    done[0] += len(members)
                continue
            del arrays, base
            block = shm.empty((len(members),) + shape, np.dtype(dtype))  # shared: helper processes read it in place
            rows = [None] * len(members)
            step = max(64, -(-len(members) // (4 * max(1, workers))))
            parts = []
            for start in range(0, len(members), step):
                part = [None] * min(step, len(members) - start)
                parts.append((start, part))
            for f in [pool.submit(copy, block, members, start, part) for start, part in parts]:
                f.result()
            for start, part in parts:
                rows[start:start + len(part)] = part
            register_rows(block, rows)
            stacks.register(("file", path), [m[0] for m in members], block)
            stacked += len(members)
    return stacked
