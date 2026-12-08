"""Which values of which files are rows of one stacked array.

After loading, same-shaped arrays of many files are stored together
(datasets.consolidate), and batched expressions produce one array for many
files (evaluation._Batch). This registry remembers that, so a later batched
expression gets its inputs as whole arrays at once instead of looking at every
file again - with 13 000 files that per-file Python work would otherwise be the
part no number of threads can speed up.

Entries hold only weak references (to the files and the array), so they never
keep data alive; a stale entry simply stops matching.
"""

import threading
import weakref

import numpy as np

_LOCK = threading.Lock()
_ENTRIES: dict = {}  # key -> list of entries (one per group of files)


class Stack:
    """`array` (rows = files, in order) or Python numbers of one type (`pytype`)."""

    __slots__ = ("files", "array_ref", "array", "pytype")

    def __init__(self, files, array, pytype=None, strong=False):
        self.files = [weakref.ref(f) for f in files]
        self.pytype = pytype
        if strong:  # a small array made just for this (one number per file)
            self.array_ref, self.array = None, array
        else:
            self.array_ref, self.array = weakref.ref(array), None

    def get(self):
        return self.array if self.array_ref is None else self.array_ref()

    def matches(self, files) -> bool:
        refs = self.files
        return len(refs) == len(files) and all(r() is f for r, f in zip(refs, files))


def register(key, files, array, pytype=None, strong=False) -> None:
    if len(files) < 2:
        return
    try:
        entry = Stack(files, array, pytype, strong)
    except TypeError:
        return
    with _LOCK:
        entries = [e for e in _ENTRIES.get(key, []) if e.get() is not None and e.files[0]() is not None]
        entries.append(entry)
        _ENTRIES[key] = entries[-8:]


def lookup(key, files):
    """(array, pytype) if `key`'s values of exactly these files are stacked, else None."""
    with _LOCK:
        entries = list(_ENTRIES.get(key, ()))
    for e in reversed(entries):
        arr = e.get()
        if arr is not None and e.matches(files):
            return arr, e.pytype
    return None


def from_column(column):
    """(array, pytype, strong) describing a list of per-file values as one stack, or None.

    Rows of one array -> that array (no copy); Python numbers of one type, or
    NumPy scalars of one dtype -> a new 1-D array.
    """
    from .heatmap_core import known_rows_view

    if len(column) < 2:
        return None
    first = column[0]
    t = type(first)
    if t is np.ndarray:
        view = known_rows_view(column)
        return (view, None, False) if view is not None else None
    if t in (float, complex, bool) and all(type(v) is t for v in column):
        return np.array(column, dtype={float: np.float64, complex: np.complex128, bool: np.bool_}[t]), t, True
    if t is int and all(type(v) is int and abs(v) < 2**31 for v in column):
        return np.array(column, dtype=np.int64), int, True
    if isinstance(first, np.generic) and first.dtype.kind in "biufc" and all(type(v) is t for v in column):
        return np.array(column, dtype=first.dtype), None, True
    return None
