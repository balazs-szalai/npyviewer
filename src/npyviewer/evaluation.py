"""Computing the plot variables: one result per variable for all files, in parallel.

* One result per variable - a *column*: the values of all loaded files, held as
  one stacked array (one row per file) where possible, as a list of per-file
  values where the files differ, or as one value shared by all (fmean & co.).
  Per-file values are only made when something asks for one file (e.g. to draw
  its line). Only the current setup is kept: changing an expression replaces its
  column and those of the expressions that use it, the old ones are freed.
  Role, row/column, style or figure options recompute nothing. Variables marked
  "Remember earlier results" also keep their earlier versions.
* Batched - element-wise expressions and functions along rows (expressions.py)
  are evaluated on whole stacked arrays, cut into cache-sized blocks of rows
  that the pool's threads write into one result array. Everything else is
  evaluated per file, chunks of files spread over the threads.
* Files - all loaded files are computed (ticking only selects rows). Added files
  are computed alone and appended; fmean & co. are taken over the ticked files.

Semantics are those of plotspec.evaluate_all: an expression sees the variables
above it, the top-level keys of the file, d (the whole file) and NumPy.
"""

import hashlib
import itertools
import keyword
import os
import threading
import time
from collections import OrderedDict
from typing import Any

from concurrent.futures.thread import ThreadPoolExecutor

import numpy as np

from . import expressions, fileagg, heatmap_core, procpool, shm, stacks
from .datapath import resolve
from .expressions import (base_namespace, elementwise, evaluate, evaluate_code, evaluate_fast,
                          expression_names, rowwise, rowwise_code)
from .plotspec import Variable

_BASE: dict | None = None
_MISSING = object()

# Names every expression can use for the file it is computed for (file keys of the same
# name win): its path, the name of its folder (e.g. one folder per run) and so on.
FILE_NAMES = ("file_path", "folder", "file_name", "path_parts")


def file_name_value(ds, name: str):
    p = ds.path
    if name == "file_path":
        return str(p)
    if name == "folder":
        return p.parent.name
    if name == "file_name":
        return p.stem
    if name == "path_parts":
        return tuple(p.parts)
    raise KeyError(name)


def _file_value(ds, name: str):
    """A top-level key of the file, or one of FILE_NAMES - or _MISSING."""
    data = ds.data
    if isinstance(data, dict) and name in data:
        return data[name]
    if name in FILE_NAMES:
        return file_name_value(ds, name)
    return _MISSING


def _base() -> dict:
    global _BASE
    if _BASE is None:
        _BASE = base_namespace()
    return _BASE


def _forget_base() -> None:
    global _BASE
    _BASE = None


expressions._USER_HOOKS.append(_forget_base)  # user functions changed


def fingerprint(files) -> str:
    """A short key for a list of files (in order)."""
    uids = np.fromiter((getattr(ds, "uid", id(ds)) for ds in files), dtype=np.int64, count=len(files))
    return f"{len(uids)}:" + hashlib.sha1(uids.tobytes()).hexdigest()[:16]


def signatures(variables: list[Variable], aggs: dict | None = None, population: str = "") -> list[tuple]:
    """Key of every variable's result: its definition + the keys of what it uses.

    aggs: {index: fileagg.AggSpec} of aggregates over files; their key also names
    the files they are taken over (`population`).
    """
    aggs = aggs or {}
    sigs, by_name = [], {}
    for i, v in enumerate(variables):
        if i in aggs:
            a = aggs[i]
            sig = ("over files", a.how, a.grid, by_name.get(a.y), by_name.get(a.x) if a.x else None,
                   by_name.get(a.by) if a.by else None, population)
            if a.where or a.param:
                sig += (by_name.get(a.where) if a.where else None, a.param,
                        by_name.get(a.default) if a.default else None, a.table)
        elif v.is_expr:
            names = expression_names(v.expr)
            used = sorted({n for n in names if n in by_name})
            sig = ("expr", v.expr, tuple((n, by_name[n]) for n in used))
            if any(n in expressions.USER_NAMES and n not in by_name for n in names):
                sig += (("user functions", expressions.USER_VERSION),)  # recomputed when they change
            mode = getattr(v, "compute", "auto")
            if mode != "auto":
                sig += (("computed", mode),)
        else:
            sig = ("path", v.path)
        sigs.append(sig)
        by_name[v.name] = sig
    return sigs


def dependencies(variables: list[Variable], aggs: dict | None = None) -> list[list[int]]:
    """For every variable, the indices of the variables above it that it uses."""
    aggs = aggs or {}
    deps, latest = [], {}
    for i, v in enumerate(variables):
        if i in aggs:
            a = aggs[i]
            deps.append(sorted(latest[n] for n in (a.y, a.x, a.by, a.where, a.default) if n and n in latest))
        else:
            deps.append(sorted({latest[n] for n in expression_names(v.expr) if n in latest}) if v.is_expr else [])
        latest[v.name] = i
    return deps


def file_namespace(data: Any) -> dict:
    """The names every expression of one file sees (besides variables)."""
    ns = dict(_base())
    ns["d"] = data
    if isinstance(data, dict):
        for k, v in data.items():
            if isinstance(k, str) and k.isidentifier() and not keyword.iskeyword(k):
                ns[k] = v
    return ns


class NotComputed(Exception):
    """A variable the figure does not use: not computed (Settings -> Compute only what the figure uses)."""

    def __init__(self, msg="not used by the figure - not computed"):
        super().__init__(msg)


class NotKept(Exception):
    """An intermediate result: computed, used, then dropped to save memory
    (Settings -> Keep intermediate results)."""

    def __init__(self, msg="only used to compute other variables - not kept in memory"):
        super().__init__(msg)


class Cancelled(Exception):
    """Raised inside background work when it was cancelled."""


# ------------------------------------------------------------------ columns
_NONE = object()
_PY_SCALAR_DTYPES = {bool: np.bool_, int: np.int64, float: np.float64, complex: np.complex128}
_SCALAR_SAFE_DTYPES = (np.dtype(np.float64), np.dtype(np.complex128), np.dtype(np.int64))


class Column:
    """One variable's values for a list of files: a stacked array (`stack`, row k =
    file k; `pytype` if the files had Python numbers), a list (`values`, may hold
    Exceptions), or one value shared by all files (`shared`)."""

    __slots__ = ("files", "fp", "stack", "pytype", "values", "shared", "_index", "group_info")

    def __init__(self, files, fp=None, stack=None, pytype=None, values=None, shared=_NONE):
        self.files = list(files)
        self.fp = fp if fp is not None else fingerprint(self.files)
        self.stack, self.pytype, self.values, self.shared = stack, pytype, values, shared
        self._index = None
        self.group_info = None

    @property
    def kind(self) -> str:
        return "shared" if self.shared is not _NONE else "stack" if self.stack is not None else "list"

    def index(self) -> dict:
        if self._index is None:
            self._index = {id(ds): k for k, ds in enumerate(self.files)}
        return self._index

    def get(self, k: int):
        if self.shared is not _NONE:
            return self.shared
        if self.stack is not None:
            v = self.stack[k]
            return self.pytype(v) if self.pytype is not None else v
        return self.values[k]

    def value_for(self, ds):
        k = self.index().get(id(ds))
        return _MISSING if k is None else self.get(k)

    def covers(self, files, fp: str) -> bool:
        if fp == self.fp:
            return True
        index = self.index()
        return all(id(ds) in index for ds in files)

    def per_file(self) -> list:
        if self.shared is not _NONE:
            return [self.shared] * len(self.files)
        if self.stack is not None:
            return [self.get(k) for k in range(len(self.files))]
        return list(self.values)

    def full_for(self, files, fp: str):
        """(array with one row per file of `files`, pytype) without per-file work, or None."""
        if self.shared is not _NONE:
            v = self.shared
            if isinstance(v, np.ndarray):
                return np.broadcast_to(v, (len(files),) + v.shape), None
            return None
        if self.stack is None:
            return None
        if fp == self.fp:
            return self.stack, self.pytype
        index = self.index()  # e.g. only the new files: a run of consecutive rows is a view
        first = index.get(id(files[0]))
        if first is not None and first + len(files) <= len(self.files) and all(
                self.files[first + k] is ds for k, ds in enumerate(files)):
            return self.stack[first:first + len(files)], self.pytype
        return None

    def merged(self, other: "Column") -> "Column":
        """This column followed by `other` (values for further files)."""
        files = self.files + other.files
        if self.kind == "stack" and other.kind == "stack" and self.pytype == other.pytype and \
                self.stack.shape[1:] == other.stack.shape[1:] and self.stack.dtype == other.stack.dtype:
            out = shm.empty((len(files),) + self.stack.shape[1:], self.stack.dtype)  # (memory limit: maybe a file)
            out[:len(self.files)] = self.stack
            out[len(self.files):] = other.stack
            return Column(files, stack=out, pytype=self.pytype)
        return Column(files, values=self.per_file() + other.per_file())

    @staticmethod
    def from_values(files, values, fp=None) -> "Column":
        """A column from per-file values, stacked where they allow it."""
        found = stacks.from_column(values) if len(values) > 1 else None
        if found is not None:
            arr, pytype, _strong = found
            return Column(files, fp, stack=arr, pytype=pytype)
        return Column(files, fp, values=list(values))


class Store:
    """The columns of the current setup, plus earlier versions of 'remembered' ones."""

    MAX_REMEMBERED = 24

    def __init__(self):
        self.columns: dict[tuple, Column] = {}
        self.weak: dict[tuple, tuple] = {}  # soften(): results held only while someone else holds them
        self.remembered: OrderedDict = OrderedDict()
        self.remember_sigs: set = set()
        self.lock = threading.Lock()

    def get(self, sig):
        with self.lock:
            col = self.columns.get(sig)
            if col is None and sig in self.remembered:
                col = self.remembered[sig]
                self.remembered.move_to_end(sig)
            if col is None and sig in self.weak:
                ref, files, fp, pytype, kind, info = self.weak[sig]
                value = ref()
                if value is None:  # nobody holds it any more: computed again when needed
                    del self.weak[sig]
                else:
                    col = Column(files, fp, stack=value, pytype=pytype) if kind == "stack" else \
                        Column(files, fp, shared=value)
                    col.group_info = info
            return col

    def soften(self) -> None:
        """Keep the results only as long as something else holds them (an array a script
        got from Session[name], a figure): then they are used again, otherwise they are
        freed and computed again when needed. Lists of values (not arrays) are dropped."""
        import weakref
        with self.lock:
            for sig, col in list(self.columns.items()):
                del self.columns[sig]
                value = col.stack if col.kind == "stack" else col.shared if col.kind == "shared" else None
                if isinstance(value, np.ndarray):
                    self.weak[sig] = (weakref.ref(value), col.files, col.fp, col.pytype, col.kind,
                                      col.group_info)
            for sig in [k for k, v in self.weak.items() if v[0]() is None]:
                del self.weak[sig]

    def put(self, sig, col: Column) -> None:
        with self.lock:
            self.columns[sig] = col

    def drop(self, sig) -> None:
        with self.lock:
            self.columns.pop(sig, None)
            self.weak.pop(sig, None)

    def keep_only(self, sigs, remember) -> None:
        """Forget columns no current variable uses (remembered ones are moved aside)."""
        with self.lock:
            self.remember_sigs |= set(remember)
            for sig in list(self.columns):
                if sig in sigs:
                    continue
                col = self.columns.pop(sig)
                if sig in self.remember_sigs:
                    self.remembered[sig] = col
                    self.remembered.move_to_end(sig)
            for sig in list(self.remembered):
                if sig in sigs:  # in use again: back to the current columns
                    self.columns[sig] = self.remembered.pop(sig)
            while len(self.remembered) > self.MAX_REMEMBERED:
                self.remembered.popitem(last=False)

    def clear(self) -> None:
        with self.lock:
            self.columns.clear()
            self.weak.clear()
            self.remembered.clear()


# --------------------------------------------------------------------- jobs
_JOB_IDS = itertools.count(1)


class Job:
    """One request: the columns of some variables for some files."""

    def __init__(self, variables: list[Variable], datasets: list, prune: bool = False, population=None,
                 want=None, keep=None, peek=None):
        """want: names of the variables needed (others are not computed unless these use them;
        None: all). keep: names whose results are kept afterwards (the others are dropped as
        soon as nothing in this job needs them any more; None: all). peek: a file whose values
        of dropped variables are remembered (for the plot setup's Result column)."""
        self.prune = prune  # make this the current setup (figure jobs only)
        self.public_variables = list(variables)
        self.datasets = list(datasets)
        self.fp = fingerprint(self.datasets)
        self.population = list(population) if population is not None else self.datasets
        # fmean(...) & co.: hidden variables for their arguments and results (fileagg.py)
        self.variables, self.aggs, public = fileagg.expand(self.public_variables)
        pop_key = fingerprint(self.population) if self.aggs else ""
        self.sigs = signatures(self.variables, self.aggs, pop_key)
        self.deps = dependencies(self.variables, self.aggs)
        self.public_index = [k for k in range(len(self.variables)) if k in public]
        self.public_sigs = [self.sigs[k] for k in self.public_index]
        by_name = {v.name: k for v, k in zip(self.public_variables, self.public_index)}
        self.want_idx = (set(self.public_index) if want is None else
                         {by_name[n] for n in want if n in by_name})
        # the Group parameters window needs the groups of every gparam(...)
        self.want_idx |= {i for i, a in self.aggs.items() if a.how == "param"}
        self.keep_idx = None if keep is None else (
            {by_name[n] for n in keep if n in by_name} | {i for i, a in self.aggs.items() if a.how == "param"})
        if self.keep_idx is not None:  # items of the files: no memory of their own (views of the loaded data)
            self.keep_idx |= {i for i, v in enumerate(self.variables) if not v.is_expr and i not in self.aggs}
        self.keep_sigs = None if self.keep_idx is None else {self.sigs[i] for i in self.keep_idx}
        self.peek = peek
        self.peeked: dict[int, Any] = {}
        self.skipped: set[int] = set()   # not computed (not wanted)
        self.released: set[int] = set()  # computed, then dropped (not kept)
        self.pending: set[int] = set()   # still to compute
        self.columns: dict[int, Column] = {}
        self.total = 0
        self.done = 0
        self._cancelled = False
        self.id = next(_JOB_IDS)
        self.used_processes = False
        self.lock = threading.Lock()
        self.finished = threading.Event()
        self.cpu_seconds = 0.0  # CPU time used by all worker threads (-> how many cores were busy)
        self.serial_seconds = 0.0  # time of the job's own (single-threaded) bookkeeping
        self.modes: dict[str, str] = {}  # variable name -> how it was computed
        self.workers = 1

    @property
    def is_finished(self) -> bool:
        return self.finished.is_set()

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    @cancelled.setter
    def cancelled(self, value: bool) -> None:
        self._cancelled = bool(value)
        if value:
            pool = procpool.get_pool()
            if pool is not None:
                pool.cancel(self.id)  # helper processes stop between files

    def values(self, ds) -> dict[str, Any]:
        """{variable name: value or Exception} for a file (after the job is done)."""
        out = {}
        for v, k in zip(self.public_variables, self.public_index):
            col = self.columns.get(k)
            value = col.value_for(ds) if col is not None else _MISSING
            if value is _MISSING:
                if k in self.peeked and ds is self.peek:
                    value = self.peeked[k]
                elif k in self.released:
                    value = NotKept()
                elif k in self.skipped:
                    value = NotComputed()
                else:
                    value = KeyError("not computed")
            out[v.name] = value
        return out

    def group_parameters(self) -> dict[str, dict]:
        """gparam(...) of the setup: {name: {owner, by, default, groups: [(label, files)]}}."""
        out = {}
        for i, spec in self.aggs.items():
            if spec.how == "param":
                col = self.columns.get(i)
                info = getattr(col, "group_info", None)
                if info is not None:
                    out.setdefault(spec.param, info)
        return out

    def column(self, name: str) -> Column | None:
        """The column of a visible variable (for code that can use stacked arrays)."""
        for v, k in zip(self.public_variables, self.public_index):
            if v.name == name:
                return self.columns.get(k)
        return None


def _kind(value):
    """How a value takes part in a batched evaluation (None: it cannot)."""
    if type(value) is np.ndarray or isinstance(value, np.generic):
        if value.dtype.kind in "biufc":
            return ("a", value.shape, value.dtype)
        return None
    t = type(value)
    if t in (float, complex, bool) or (t is int and abs(value) < 2**31):
        return ("p", t)
    return None


def _bounds(n: int, parts: int) -> list[tuple[int, int]]:
    """Split range(n) into `parts` consecutive pieces."""
    parts = max(1, min(parts, n))
    cuts = [round(i * n / parts) for i in range(parts + 1)]
    return [(a, b) for a, b in zip(cuts, cuts[1:]) if b > a]


_BLOCK_VALUES = 1 << 19  # values per block (~4 MB of float64): fits the CPU caches


class _Batch:
    """One expression for a group of files with equally shaped inputs, on their
    stacked data: blocks of rows - or, for very long rows, pieces of the last axis -
    are computed by the pool's threads and written into one result array.

    inputs: name -> (full array with one row per file, or None; per-file values or
    None; shape of one file's value; is a Python number).
    mode: "elementwise", "rows" (functions along rows) or "forced" (the user's
    "all files at once": the expression as written, on the stacked arrays).
    """

    @classmethod
    def prepare(cls, job: Job, i: int, files: list, specs: dict, mode: str) -> "_Batch | None":
        self = cls()
        self.i, self.expr, self.files = i, job.variables[i].expr, files
        self.failed, self.error = False, None
        self.code, self.scalar_result = None, False
        n = len(files)
        if not specs:
            return None
        shapes = {name: sp[2] for name, sp in specs.items()}
        k = max(len(sh) for sh in shapes.values())
        whole_rows = mode in ("rows", "forced")
        if mode == "rows":  # functions along the rows: 1-D arrays (or numbers) per file only
            if n < 2 or k != 1 or any(len(sh) > 1 for sh in shapes.values()):
                return None
            compiled = rowwise_code(self.expr, tuple(sorted((name, len(sh)) for name, sh in shapes.items())))
            if compiled is None:
                return None
            self.code, rank = compiled
            self.scalar_result = rank == 0
        elif mode == "elementwise":
            try:
                row_shape = np.broadcast_shapes(*shapes.values())
            except ValueError:
                return None
        else:  # forced: per-file numbers become a column (n, 1); arrays keep their shape
            k = max(k, 1)
        self.inputs = {}  # name -> (full array or None, rows, shape for one row with leading axis)
        for name, (full, rows, shape, _py) in specs.items():
            sh = (1,) * (k - len(shape)) + shape
            self.inputs[name] = (None if full is None else full.reshape((n,) + sh), rows, sh)
        try:
            if whole_rows:  # probe with the first file: the result's length and type
                probe = self._evaluate(0, 1, None)
                if mode == "forced" and type(probe) is np.ndarray and probe.ndim == 1 and probe.shape == (1,):
                    self.scalar_result = True
                    probe = probe.reshape(1, 1)
                if type(probe) is not np.ndarray or probe.ndim < 2 or probe.shape[0] != 1 or (
                        mode == "rows" and (probe.ndim != 2 or (self.scalar_result and probe.shape[1] != 1))):
                    return None
                self.shape = (n,) + probe.shape[1:]
                row_shape = probe.shape[1:]
            else:  # a tiny probe: is it really element-wise here, and what type is the result?
                self.shape = (n,) + row_shape
                probe = self._evaluate(0, 1, slice(0, 2) if row_shape else None)
                want = (1,) + row_shape[:-1] + ((min(2, row_shape[-1]),) if row_shape else ())
                if type(probe) is not np.ndarray or probe.shape != want:
                    return None
        except Exception as e:  # noqa: BLE001 - computed per file instead (or the error, if forced)
            if mode == "forced":
                self.error = e
                self.blocks, self.out = [], None
                return self
            return None
        self.out = shm.empty(self.shape, dtype=probe.dtype)  # (helper processes can read it in place)
        per_row = max(int(np.prod(row_shape)), 1) if row_shape else 1
        if whole_rows:
            per_row = max([per_row] + [int(np.prod(sp[2])) for sp in specs.values() if sp[2]])
        self.blocks = []
        if per_row <= _BLOCK_VALUES or not row_shape or whole_rows:  # whole rows
            step = max(1, _BLOCK_VALUES // per_row)
            step = max(1, min(step, -(-n // (4 * job.workers))))  # >= ~4 blocks per thread (even load)
            for a in range(0, n, step):
                b = min(n, a + step)
                self.blocks.append(((a, b, None), b - a))
        else:  # long rows: pieces of the last axis
            length = row_shape[-1]
            pieces = min(length, -(-per_row // _BLOCK_VALUES))
            width = -(-length // pieces)
            for a in range(n):
                cuts = list(range(0, length, width))
                for c in cuts:
                    self.blocks.append(((a, a + 1, slice(c, min(length, c + width))), 1 if c == cuts[-1] else 0))
        return self

    def _evaluate(self, a: int, b: int, cols):
        local = {}
        for name, (full, rows, sh) in self.inputs.items():
            if full is not None:
                blk = full[a:b]
            elif b - a == 1:
                blk = np.asarray(rows[a]).reshape((1,) + sh)
            else:
                blk = np.stack(rows[a:b]).reshape((b - a,) + sh)
            if cols is not None and blk.ndim > 1 and blk.shape[-1] != 1:
                blk = blk[..., cols]
            local[name] = blk
        if self.code is not None:
            return evaluate_code(self.code, local)
        result = evaluate_fast(self.expr, local)
        if self.scalar_result and type(result) is np.ndarray and result.ndim == 1:
            result = result.reshape(-1, 1)
        return result

    def run_block(self, job: Job, block) -> None:
        if self.failed or job.cancelled:
            return
        a, b, cols = block
        target = self.out[a:b] if cols is None else self.out[a:b, ..., cols]
        try:
            result = self._evaluate(a, b, cols)
            if type(result) is not np.ndarray or result.shape != target.shape or result.dtype != target.dtype:
                raise ValueError("computed for all files at once, the result needs one row per file "
                                 f"(got shape {getattr(result, 'shape', type(result).__name__)} for {b - a} files; "
                                 "per-file numbers are columns of shape (files, 1) - use keepdims=True in reductions)")
            target[...] = result
        except Exception as e:  # noqa: BLE001 - the group is then computed per file (or the error)
            self.failed, self.error = True, e

    def result(self):
        """The stacked result (one row per file), or None if it failed."""
        if self.failed or self.out is None:
            return None
        return self.out[:, 0] if self.scalar_result else self.out


class Evaluator:
    def __init__(self, workers: int = 0):
        self.workers = 0
        self.pool: ThreadPoolExecutor | None = None
        self.set_workers(workers)
        self.store = Store()
        self._inflight: dict[tuple, threading.Event] = {}
        self._inflight_lock = threading.Lock()

    @staticmethod
    def auto_workers() -> int:
        return max(1, os.cpu_count() or 1)

    def set_workers(self, workers: int) -> None:
        workers = workers if workers and workers > 0 else self.auto_workers()
        if workers == self.workers and self.pool is not None:
            return
        old = self.pool
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="npycompute")
        self.workers = workers
        if old is not None:
            old.shutdown(wait=False)

    def forget(self) -> None:
        """Drop every result (e.g. after reloading the files)."""
        self.store.clear()

    # ------------------------------------------------------------------ jobs
    def start(self, variables: list[Variable], datasets: list, prune: bool = False,
              population: list | None = None, want=None, keep=None, peek=None) -> Job:
        """Start computing what is missing; returns at once (job.is_finished tells).

        datasets: the files to compute (the figure passes all loaded files).
        population: the files fmean & co. are taken over (default: datasets).
        prune: this is the current setup - forget results no variable of it uses.
        want / keep / peek: see Job (lazy evaluation, dropping intermediate results).
        """
        job = Job(variables, datasets, prune, population, want=want, keep=keep, peek=peek)
        job.workers = self.workers
        missing = {}
        for i, sig in enumerate(job.sigs):
            col = self.store.get(sig)
            if col is not None and col.covers(job.datasets, job.fp):
                job.columns[i] = col
            else:
                index = col.index() if col is not None else {}
                missing[i] = [ds for ds in job.datasets if id(ds) not in index]
        # only what is wanted, and what that needs (e.g. the arguments of fmean & co. only if
        # their aggregate is missing; variables the figure does not use: not at all)
        for j in sorted(missing, reverse=True):
            if j in job.want_idx or any(j in job.deps[k] for k in missing if k != j):
                continue
            del missing[j]
            job.skipped.add(j)
        job.pending = set(missing)
        job.total = sum(len(f) for f in missing.values())
        if job.total == 0:
            self._finish(job)
            return job
        level = []
        for i in range(len(job.variables)):
            level.append(1 + max((level[j] for j in job.deps[i]), default=-1))
        stages = {}
        for i in missing:
            stages.setdefault(level[i], []).append(i)
        plan = [[(i, missing[i]) for i in stages[lv]] for lv in sorted(stages)]
        threading.Thread(target=self._coordinate, args=(job, plan), daemon=True,
                         name="npycompute-job").start()
        return job

    def compute(self, variables: list[Variable], datasets: list, population: list | None = None) -> Job:
        """Like start(), but waits until everything is computed."""
        job = self.start(variables, datasets, population=population)
        job.finished.wait()
        return job

    def try_expression(self, upto: list[Variable], expr: str, ds, population: list | None = None) -> Any:
        """Value (or Exception) of a new expression after the variables `upto`, for one file.

        population: the files fmean(...) & co. are taken over (default: just ds)."""
        if ds is not None and fileagg.uses_file_functions(expr):
            files = list(population or [ds])
            if ds not in files:
                files.append(ds)
            probe = Variable(name="__try__", expr=expr)
            job = self.compute(list(upto) + [probe], files)
            return job.values(ds).get("__try__")
        job = self.compute(upto, [ds] if ds is not None else [])
        ns = file_namespace(ds.data if ds is not None else None)
        if ds is not None:
            data = ds.data
            for name in FILE_NAMES:  # (a key of the file with the same name wins)
                if not (isinstance(data, dict) and name in data):
                    ns[name] = file_name_value(ds, name)
            for name, value in job.values(ds).items():
                if not isinstance(value, Exception):
                    ns[name] = value
        try:
            return evaluate(expr, ns)
        except Exception as e:  # noqa: BLE001 - reported to the user
            return e

    # ------------------------------------------------- averaging over files
    def parallel_accumulate(self, counter=None, cancelled=None):
        """A drop-in for heatmap_core.accumulate that splits the files over the
        threads and merges the partial results. Call it from a thread that is not
        one of the pool's own (it waits for the pool).

        counter: optional [files_done, cpu_seconds] list, updated as files finish.
        cancelled(): optional; when it returns True the work stops (Cancelled is raised).
        """
        lock = threading.Lock()

        def progress(n=1):
            if cancelled is not None and cancelled():
                raise Cancelled()
            if counter is not None:
                with lock:
                    counter[0] += n

        def part(x0, xs, rows):
            cpu = time.thread_time()
            try:
                return heatmap_core.accumulate(x0, xs, rows, progress)
            finally:
                if counter is not None:
                    with lock:
                        counter[1] += time.thread_time() - cpu

        def run(x0, xs, rows):
            # pieces of about one block (~4 MB) each, handed to whichever thread is free
            n = len(xs)
            per_piece = max(1, 4_000_000 // max(8 * np.size(x0), 1))
            pieces = max(min(self.workers, n), -(-n // per_piece))
            if pieces <= 1 or self.workers == 1:
                return part(x0, xs, rows)
            futures = [self.pool.submit(part, x0, xs[a:b], rows[a:b]) for a, b in _bounds(n, pieces)]
            result = None
            for f in futures:
                acc = f.result()
                result = acc if result is None else heatmap_core.merge_accumulated(result, acc)
            return result

        return run

    # ------------------------------------------------------------- internals
    def _coordinate(self, job: Job, plan: list) -> None:
        """Runs one job: level after level, each level's work spread over the pool."""
        try:
            for stage in plan:
                if job.cancelled:
                    break
                self._run_stage(job, stage)
                job.pending -= {i for i, _ in stage}
                if job.keep_idx is not None and not job.cancelled:
                    self._release(job)
        except Exception as e:  # noqa: BLE001 - a bug must not leave the job hanging
            import traceback
            traceback.print_exc()
            for stage in plan:
                for i, files in stage:
                    if i not in job.columns:
                        job.columns[i] = Column(job.datasets, job.fp, values=[RuntimeError(f"internal error: {e}")]
                                                * len(job.datasets))
        finally:
            self._finish(job)

    def _run_stage(self, job: Job, stage: list) -> None:
        """All variables of one level (they do not depend on each other)."""
        claimed, waiting, work = [], [], []
        with self._inflight_lock:  # a value another job is computing right now: wait for it
            for i, files in stage:
                sig = job.sigs[i]
                event = self._inflight.get(sig)
                if event is None:
                    event = self._inflight[sig] = threading.Event()
                    claimed.append((sig, event))
                    work.append((i, files))
                else:
                    waiting.append((i, files, event))
        try:
            t0 = time.perf_counter()
            tasks = [self._plan(job, i, files) for i, files in work]
            job.serial_seconds += time.perf_counter() - t0
            for task in tasks:
                for f in task.futures:
                    f.result()
            t0 = time.perf_counter()
            for task in tasks:
                if not job.cancelled:
                    task.finish(self, job)
            job.serial_seconds += time.perf_counter() - t0
        finally:
            with self._inflight_lock:
                for sig, event in claimed:
                    self._inflight.pop(sig, None)
                    event.set()
        for i, files, event in waiting:
            while not event.wait(0.1):
                if job.cancelled:
                    return
            col = self.store.get(job.sigs[i])
            if col is not None and col.covers(job.datasets, job.fp):
                job.columns[i] = col
                with job.lock:
                    job.done += len(files)
            elif not job.cancelled:  # the other job was cancelled meanwhile: compute it here
                task = self._plan(job, i, [ds for ds in files if col is None or id(ds) not in col.index()])
                for f in task.futures:
                    f.result()
                task.finish(self, job)

    def _plan(self, job: Job, i: int, files: list) -> "_Task":
        """Start computing variable i for `files` (futures on the pool)."""
        var = job.variables[i]
        if i in job.aggs:
            return _AggregateTask(job, i, files)
        alias = self._alias_of(job, i)
        if alias is not None:
            return _AliasTask(job, i, alias, files)
        if not var.is_expr:
            return _PathTask(self, job, i, files)
        return _ExprTask(self, job, i, files)

    @staticmethod
    def _alias_of(job: Job, i: int):
        """Index of the variable this one just repeats ("b = a"), or None."""
        expr = (job.variables[i].expr or "").strip()
        if expr.isidentifier():
            for j in job.deps[i]:
                if job.variables[j].name == expr:
                    return j
        return None

    def _set_column(self, job: Job, i: int, new: Column) -> None:
        """Store variable i's values for some files (merged with what was there)."""
        sig = job.sigs[i]
        old = self.store.get(sig)
        if old is not None and not old.covers(new.files, new.fp):
            col = old.merged(new)
        else:
            col = new
        job.columns[i] = col
        self.store.put(sig, col)

    def _note_mode(self, job: Job, i: int, mode: str) -> None:
        name = job.variables[i].name
        if fileagg.is_hidden(name):  # fmean(...) & co.: shown under the variable that uses it
            try:
                owner = job.public_variables[int(name[len(fileagg.PREFIX):].split("_")[0])].name
            except (ValueError, IndexError):
                return
            spec = job.aggs.get(i)
            part = f"{spec.how} over files: {mode}" if spec else f"its argument: {mode}"
            key = owner + " - parts"
            job.modes[key] = "; ".join(filter(None, [job.modes.get(key), part]))
            return
        job.modes[name] = mode

    def _release(self, job: Job) -> None:
        """Drop results nothing in this job needs any more and that are not to be kept
        (intermediate variables): memory instead of time (they are computed again if needed)."""
        for i in list(job.columns):
            if i in job.keep_idx or any(i in job.deps[k] for k in job.pending):
                continue
            col = job.columns.pop(i)
            if job.peek is not None and i in job.public_index:
                value = col.value_for(job.peek)
                if value is not _MISSING:
                    job.peeked[i] = value
            job.released.add(i)
            if job.sigs[i] not in job.keep_sigs:
                self.store.drop(job.sigs[i])

    def _finish(self, job: Job) -> None:
        if job.keep_idx is not None and not job.cancelled:
            self._release(job)  # (also results that were already there)
        if job.prune and not job.cancelled:
            remember = {sig for v, sig in zip(job.variables, job.sigs) if getattr(v, "remember", False)}
            sigs = set(job.sigs) if job.keep_sigs is None else set(job.keep_sigs)
            self.store.keep_only(sigs, remember)
        job.finished_at = time.perf_counter()
        job.finished.set()

    # per-file evaluation, shared by the tasks
    @staticmethod
    def file_keys(job: Job) -> set:
        """Top-level key names found in any of the job's files (computed once per job)."""
        keys = getattr(job, "_file_keys", None)
        if keys is None:
            keys = set()
            for ds in job.datasets:
                if isinstance(ds.data, dict):
                    keys.update(k for k in ds.data if isinstance(k, str))
            keys.update(FILE_NAMES)
            job._file_keys = keys
        return keys

    def locals_for(self, job: Job, i: int, ds) -> dict:
        """Per-file names an expression sees: d, the file's top-level keys (they win
        over d, as in evaluate_all), then the variables it uses (failed ones left out)."""
        data = ds.data
        local = {"d": data}
        expr = job.variables[i].expr or ""
        for name in FILE_NAMES:
            if name in expr:  # (cheap test; the path names are made only when used)
                local[name] = file_name_value(ds, name)
        if isinstance(data, dict):
            for k, v in data.items():
                if isinstance(k, str) and k.isidentifier() and not keyword.iskeyword(k):
                    local[k] = v
        for j in job.deps[i]:
            col = job.columns.get(j)
            value = col.value_for(ds) if col is not None else _MISSING
            if value is not _MISSING and not isinstance(value, Exception):
                local[job.variables[j].name] = value
        return local

    def eval_per_file(self, job: Job, i: int, files: list) -> list:
        expr = job.variables[i].expr
        out = []
        for ds in files:
            if job.cancelled:
                out.append(Cancelled())
                continue
            ns = dict(_base())
            ns.update(self.locals_for(job, i, ds))
            try:
                value = evaluate(expr, ns)
            except NameError as e:
                value = self._hidden_error(job, i, ds) or e
            except Exception as e:  # noqa: BLE001 - shown to the user
                value = e
            out.append(value)
        return out

    # ---- helper processes (procpool.py)
    def process_plan(self, job: Job, i: int, files: list):
        """How to compute these files in helper processes - or None (threads are as good:
        no helpers, cheap expression, user functions the helpers cannot have)."""
        pool = procpool.get_pool()
        if pool is None or pool.ready == 0 or len(files) < 2:
            return None
        expr = job.variables[i].expr
        names = expression_names(expr)
        if expressions.USER_SOURCE is None and any(n in expressions.USER_NAMES for n in names):
            return None
        if len(files) <= 2 * pool.ready:  # a few (heavy?) ones, e.g. once per group: all to the helpers
            return _Plan(pool, _NO_PROBE, None)
        t0 = time.perf_counter()
        probe = self.eval_per_file(job, i, files[:1])[0]
        seconds = time.perf_counter() - t0
        with job.lock:
            job.cpu_seconds += seconds
        if seconds * (len(files) - 1) < 0.03 * max(1, pool.ready):
            return _Plan(None, probe, None)  # cheap: threads (the probe is kept)
        out = None
        if type(probe) is np.ndarray and probe.dtype.kind in "biufc" and probe.nbytes >= 1024:
            out = shm.empty((len(files),) + probe.shape, probe.dtype, force=True)
            if shm.block_of(out) is not None:
                out[0] = probe
                probe = out[0]
            else:
                out = None
        return _Plan(pool, probe, out)

    def eval_in_process(self, job: Job, i: int, files: list, plan, start: int) -> list:
        """eval_per_file() in a helper process (falls back to this process)."""
        if job.cancelled:
            return [Cancelled()] * len(files)
        expr = job.variables[i].expr
        dep_cols = {job.variables[j].name: job.columns.get(j) for j in job.deps[i]}
        keys = self.file_keys(job)
        base = _base()
        inputs, stacked, per_file = {}, {}, [{} for _ in files]
        for name in dict.fromkeys(expression_names(expr)):
            col = dep_cols.get(name)
            if col is not None:
                if col.kind == "shared":
                    if not isinstance(col.shared, Exception):
                        inputs[name] = col.shared
                    continue
                values = [col.value_for(ds) for ds in files]
            elif name == "d":
                values = [ds.data for ds in files]
            elif name in keys:
                values = [_file_value(ds, name) for ds in files]
            elif name in base:
                continue
            else:
                continue  # unknown: NameError in the helper, as here
            if type(values[0]) is np.ndarray and len(values) > 1:
                view = heatmap_core.known_rows_view(values)
                if view is not None:
                    stacked[name] = view
                    continue
            for k, v in enumerate(values):
                if v is not _MISSING and not isinstance(v, Exception):
                    per_file[k][name] = v
        out_desc = shm.describe(plan.out) if plan.out is not None else None  # an explicit reference, never a copy
        task = ("eval", job.id, expr, expressions.USER_VERSION, expressions.USER_SOURCE, inputs, stacked,
                per_file, out_desc, start, len(files))
        try:
            reply = plan.pool.call(task, wait=False)  # all helpers busy: this thread computes it
        except procpool.WorkerDied as e:
            if "ended" not in str(e):  # no helper (any more): here
                return self.eval_per_file(job, i, files)
            # it crashed on these files - computing them here could crash the viewer too
            err = RuntimeError("the helper process computing this ended unexpectedly "
                               "(a crash in the code it ran?)")
            return [err] * len(files)
        except Exception:  # noqa: BLE001 - data that cannot be sent: here then
            return self.eval_per_file(job, i, files)
        if reply is None or reply[0] != "done":
            return self.eval_per_file(job, i, files)
        job.used_processes = True
        with job.lock:
            job.cpu_seconds += reply[2]
        out = []
        for k, (ds, v) in enumerate(zip(files, reply[1])):
            if isinstance(v, str) and v == procpool._WRITTEN:
                v = plan.out[start + k]
            elif isinstance(v, str) and v == procpool._CANCELLED:
                v = Cancelled()
            elif isinstance(v, NameError):
                v = self._hidden_error(job, i, ds) or v
            out.append(v)
        return out

    @staticmethod
    def _hidden_error(job: Job, i: int, ds):
        """The error of a hidden variable (fmean(...) & co.) this one could not use."""
        for j in job.deps[i]:
            if fileagg.is_hidden(job.variables[j].name):
                col = job.columns.get(j)
                value = col.value_for(ds) if col is not None else None
                if isinstance(value, Exception):
                    return value
        return None


_NO_PROBE = object()


class _Plan:
    """Helper processes for one expression: the pool (None: threads), the result of
    the first file (computed to see what it costs), the shared output array or None."""

    def __init__(self, pool, probe, out):
        self.pool, self.probe, self.out = pool, probe, out


def _done_future(value):
    from concurrent.futures import Future
    f = Future()
    f.set_result(value)
    return f


# -------------------------------------------------------------------- tasks
class _Task:
    futures: list = []

    def _timed(self, job: Job, fn, count: int, *args):
        if job.cancelled:
            return None
        cpu = time.thread_time()
        try:
            return fn(*args)
        finally:
            with job.lock:
                job.cpu_seconds += time.thread_time() - cpu
                job.done += count


class _PathTask(_Task):
    """A key path of the files: read per file (in chunks), kept stacked if possible."""

    def __init__(self, ev: Evaluator, job: Job, i: int, files: list):
        self.i, self.files = i, files
        path = job.variables[i].path
        self.hit = stacks.lookup(("file", tuple(path or ())), files)
        if self.hit is not None:  # stacked when loading: nothing to read
            self.futures = []
            return
        self.parts = _bounds(len(files), ev.workers * 2)
        self.futures = [ev.pool.submit(self._timed, job, self._read, b - a, path, files[a:b])
                        for a, b in self.parts]

    @staticmethod
    def _read(path, files):
        out = []
        for ds in files:
            try:
                if ds.data is None:
                    raise ValueError("no file loaded")
                out.append(resolve(ds.data, path))
            except Exception as e:  # noqa: BLE001 - shown to the user
                out.append(e)
        return out

    def finish(self, ev: Evaluator, job: Job) -> None:
        if self.hit is not None:
            arr, pytype = self.hit
            col = Column(self.files, stack=arr, pytype=pytype)
            with job.lock:
                job.done += len(self.files)
        else:
            values = [v for f in self.futures for v in (f.result() or [])]
            col = Column.from_values(self.files, values)
        ev._set_column(job, self.i, col)
        ev._note_mode(job, self.i, "read from the files")


class _AliasTask(_Task):
    """'b = a': the very same column."""

    def __init__(self, job: Job, i: int, j: int, files: list):
        self.i, self.j, self.files = i, j, files
        self.futures = []

    def finish(self, ev: Evaluator, job: Job) -> None:
        src = job.columns.get(self.j)
        if src is not None and src.covers(self.files, fingerprint(self.files)) and (
                src.kind != "list" or not any(isinstance(v, Exception) for v in src.values)):
            ev._set_column(job, self.i, src)
            ev._note_mode(job, self.i, f"same as {job.variables[self.j].name}")
            with job.lock:
                job.done += len(self.files)
            return
        values = ev.eval_per_file(job, self.i, self.files)
        ev._set_column(job, self.i, Column.from_values(self.files, values))
        ev._note_mode(job, self.i, "per file")


def _short_repr(value) -> str:
    """A default value as the user would type it."""
    if isinstance(value, np.ndarray):
        if value.size <= 12:
            return repr(value.tolist())
        return f"array {value.shape}"
    if isinstance(value, np.generic):
        value = value.item()
    text = repr(value)
    return text if len(text) <= 80 else text[:77] + "..."


class _AggregateTask(_Task):
    """fmean(y[, x]) & co.: one aggregate over the population (fileagg.py)."""

    def _by_value(self, job, spec, cy, bs, idf, names):
        """fgroup / fvalues / gparam: (column, note) from the group values `bs` of the counted files."""
        groups = fileagg.groups_of(bs)
        note = f", {len(groups)} groups"
        if spec.how == "values":
            return Column(self.files, shared=fileagg.group_values(bs)), note
        index = {k: g for g, (k, _, _) in enumerate(groups)}
        if spec.how == "group":
            values = []
            for ds in self.files:
                b = cy.value_for(ds) if cy is not None else _MISSING
                if isinstance(b, Exception) or b is _MISSING:
                    values.append(b if isinstance(b, Exception) else KeyError("no group value"))
                    continue
                g = index.get(fileagg.group_key(b))
                values.append(KeyError("its group has no ticked file") if g is None else g)
            return Column(self.files, values=values), note
        # gparam: the user's value for the file's group, else the default
        table = dict(spec.table)
        cd = job.columns.get(idf) if idf is not None else None
        parsed, ns, values = {}, None, []
        for ds in self.files:
            b = cy.value_for(ds) if cy is not None else _MISSING
            if isinstance(b, Exception) or b is _MISSING:
                values.append(b if isinstance(b, Exception) else KeyError("no group value"))
                continue
            label = fileagg.group_label(b)
            text = table.get(label)
            if text is not None:
                if label not in parsed:
                    try:
                        if ns is None:
                            ns = dict(_base())
                        parsed[label] = evaluate(text, ns)
                    except Exception as e:  # noqa: BLE001
                        parsed[label] = ValueError(f'gparam "{spec.param}", group {label}: {text!r}: {e}')
                values.append(parsed[label])
                continue
            if label in parsed:  # one value per group (also the default: the group's first file's)
                values.append(parsed[label])
                continue
            d = cd.value_for(ds) if cd is not None else _MISSING
            if not isinstance(d, Exception):
                parsed[label] = d
            if d is _MISSING:
                d = KeyError(f'gparam "{spec.param}": no value for group {label} - set it in '
                             "Tools → Group parameters, or give default=")
                parsed[label] = d
            values.append(d)
        default = None
        if cd is not None and self.files:
            d0 = cd.value_for(self.files[0])
            if d0 is not _MISSING and not isinstance(d0, Exception):
                default = _short_repr(d0)
        try:
            owner = job.public_variables[int(names[self.i][len(fileagg.PREFIX):].split("_")[0])].name
        except (ValueError, IndexError):
            owner = ""
        self.info = {"owner": owner, "by": job.variables[names.index(spec.y)].expr, "default": default,
                     "groups": [(fileagg.group_label(v), n) for _, v, n in groups]}
        col = Column(self.files, values=values)
        if values and all(v is values[0] for v in values):
            col = Column(self.files, shared=values[0])
        return col, note

    def __init__(self, job: Job, i: int, files: list):
        self.i, self.files = i, files
        self.futures = []

    def finish(self, ev: Evaluator, job: Job) -> None:
        spec = job.aggs[self.i]
        names = [v.name for v in job.variables]
        iy = names.index(spec.y)
        ix = names.index(spec.x) if spec.x else None
        ib = names.index(spec.by) if spec.by else None
        iw = names.index(spec.where) if spec.where else None
        idf = names.index(spec.default) if spec.default else None
        cpu = time.thread_time()
        cy = job.columns.get(iy)
        cx = job.columns.get(ix) if ix is not None else None
        cb = job.columns.get(ib) if ib is not None else None
        cw = job.columns.get(iw) if iw is not None else None
        counter = [0, 0.0]
        ys, xs, bs, used = [], [], [], []
        first_error = None
        for ds in job.population:
            y = cy.value_for(ds) if cy is not None else _MISSING
            x = cx.value_for(ds) if cx is not None else None
            b = cb.value_for(ds) if cb is not None else None
            w = cw.value_for(ds) if cw is not None else True
            bad = [v for v in (y, x, b, w) if isinstance(v, Exception)]
            if y is _MISSING or x is _MISSING or b is _MISSING or w is _MISSING or bad:
                if first_error is None and bad:
                    first_error = bad[0]
                continue
            if cw is not None:
                if np.size(w) != 1:
                    first_error = first_error or ValueError(
                        "where= needs one True/False per file, e.g. where=freq < 150000")
                    continue
                if not bool(np.asarray(w).reshape(())):
                    continue
            ys.append(y)
            xs.append(x)
            bs.append(b)
            used.append(ds)
        acc = ev.parallel_accumulate(counter)
        groups_note = ""
        try:
            if not ys and first_error is not None:
                raise first_error
            if spec.how in ("group", "values", "param"):
                col, groups_note = self._by_value(job, spec, cy, ys, idf, names)
            elif ib is None:
                x0, result = fileagg.over_files(spec.how, ys, xs if ix is not None else None, spec.grid, acc)
                if ix is None or x0 is None:
                    col = Column(self.files, shared=result)
                else:
                    values = []
                    for ds in self.files:
                        x = cx.value_for(ds) if cx is not None else None
                        values.append(x if isinstance(x, Exception) else
                                      fileagg.at_file(x0, result, None if x is _MISSING else x))
                    col = Column(self.files, values=values)
                    if all(v is result for v in values):
                        col = Column(self.files, shared=result)
            else:  # groups of files with the same value of by=
                per_file = fileagg.over_files_by(spec.how, ys, xs if ix is not None else None, bs, spec.grid, acc)
                by_key = {fileagg.group_key(b): r for b, r in zip(bs, per_file)}
                groups_note = f", {len(by_key)} groups"
                values = []
                for ds in self.files:
                    b = cb.value_for(ds) if cb is not None else _MISSING
                    if isinstance(b, Exception) or b is _MISSING:
                        values.append(b if isinstance(b, Exception) else KeyError("no group value"))
                        continue
                    found = by_key.get(fileagg.group_key(b))
                    if found is None:  # not ticked: its group's result, if that group has ticked files
                        values.append(KeyError("its group has no ticked file"
                                               + (" (with where=)" if cw is not None else "")))
                        continue
                    x0, result = found
                    x = cx.value_for(ds) if cx is not None else None
                    values.append(result if x0 is None or x is None or isinstance(x, Exception)
                                  else fileagg.at_file(x0, result, x))
                col = Column(self.files, values=values)
                if values and all(v is values[0] for v in values):
                    col = Column(self.files, shared=values[0])
        except Exception as e:  # noqa: BLE001 - shown to the user (for every file)
            col = Column(self.files, values=[e] * len(self.files))
        ev._set_column(job, self.i, col)
        if getattr(self, "info", None) is not None:
            job.columns[self.i].group_info = self.info  # for the Group parameters window
        # the arguments were only needed for this: free them (recomputed if ever needed again)
        for k in (iy, ix, ib, iw, idf):
            if k is not None and fileagg.is_hidden(names[k]):
                ev.store.drop(job.sigs[k])
        counted = f"{len(used)} of {len(job.population)}" if cw is not None else f"{len(job.population)}"
        ev._note_mode(job, self.i, f"over {counted} files{groups_note}")
        with job.lock:
            job.done += len(self.files)
            job.cpu_seconds += time.thread_time() - cpu + counter[1]


class _ExprTask(_Task):
    """An expression: batched on stacked arrays where possible, else per file."""

    def __init__(self, ev: Evaluator, job: Job, i: int, files: list):
        self.ev, self.i, self.files = ev, i, files
        self.fp = fingerprint(files) if files is not job.datasets else job.fp
        var = job.variables[i]
        mode = getattr(var, "compute", "auto")
        self.batches, self.single, self.futures = [], [], []
        self.in_processes = False
        self.forced_error = None
        self.shared = self._shared_inputs(ev, job)
        self.groups = None
        if self.shared is not None:  # only values shared by all files (fmean & co.): computed once
            self.single_parts = []
            return
        self.groups = self._grouped_inputs(ev, job)
        if self.groups is not None:  # inputs the same within groups of files: once per group
            reps = [members[0] for members in self.groups]
            self.futures = self._per_file(ev, job, reps)
            self.single_parts = self.futures
            return
        if mode == "per_file" or len(files) == 0:
            self.single = files
        else:
            info, kind = elementwise(var.expr), "elementwise"
            if info is None:
                info, kind = rowwise(var.expr), "rows"
            if mode == "all_files":
                kind = "forced"
                info = info or _AllNames(var.expr)
            if info is None or (len(files) < 2 and kind != "forced"):
                self.single = files
            else:
                self._make_batches(job, info, kind)
        for b in self.batches:
            self.futures += [ev.pool.submit(self._timed, job, b.run_block, count, job, block)
                             for block, count in b.blocks]
        single = self._per_file(ev, job, self.single) if self.single else []
        self.single_parts = single
        self.futures += single

    def _per_file(self, ev: Evaluator, job: Job, files: list) -> list:
        """Futures, each giving the values of consecutive files: in helper processes
        when that pays off (procpool.py), else in threads."""
        i = self.i
        plan = ev.process_plan(job, i, files) if len(files) >= 2 else None
        if plan is None:
            parts = _bounds(len(files), ev.workers * 2)
            return [ev.pool.submit(self._timed, job, ev.eval_per_file, b - a, job, i, files[a:b]) for a, b in parts]
        if plan.probe is _NO_PROBE:
            self.in_processes = True
            return [ev.pool.submit(self._timed, job, ev.eval_in_process, 1, job, i, [ds], plan, 0) for ds in files]
        with job.lock:
            job.done += 1
        first = _done_future([plan.probe])
        rest = files[1:]
        if plan.pool is None:  # cheap: threads
            parts = _bounds(len(rest), ev.workers * 2)
            return [first] + [ev.pool.submit(self._timed, job, ev.eval_per_file, b - a, job, i, rest[a:b])
                              for a, b in parts]
        self.in_processes = True
        # chunks go to whichever is free: a helper process, or else the thread itself
        parts = _bounds(len(rest), (plan.pool.ready + ev.workers) * 3)
        return [first] + [ev.pool.submit(self._timed, job, ev.eval_in_process, b - a, job, i, rest[a:b], plan, 1 + a)
                          for a, b in parts]

    # ---- inputs
    def _shared_inputs(self, ev: Evaluator, job: Job):
        """{name: value} if every per-file input of the expression is one value shared by
        all files (or there are none - then the result is the same for all files too)."""
        i = self.i
        names = expression_names(job.variables[i].expr)
        dep_cols = {job.variables[j].name: job.columns.get(j) for j in job.deps[i]}
        keys = ev.file_keys(job)
        base = _base()
        shared, any_shared = {}, False
        for name in dict.fromkeys(names):
            col = dep_cols.get(name)
            if col is not None:
                if col.kind != "shared" or isinstance(col.shared, Exception):
                    return None
                shared[name] = col.shared
                any_shared = True
            elif name in keys or name == "d" or name not in base:
                return None  # a file key, the file itself, or unknown (per-file NameError)
        return shared if any_shared else None

    def _grouped_inputs(self, ev: Evaluator, job: Job):
        """[[files with the same inputs], ...] if the expression uses a value that is the
        same within groups of files (fmean(..., by=...), or shared) and the files fall
        into clearly fewer groups than there are files - then it is evaluated once per
        group. Grouped inputs are compared by identity, all other per-file inputs by
        content (e.g. a frequency axis that every file has its own copy of)."""
        i, files = self.i, self.files
        if len(files) < 4:
            return None
        names = list(dict.fromkeys(expression_names(job.variables[i].expr)))
        dep_cols = {job.variables[j].name: job.columns.get(j) for j in job.deps[i]}
        keys = ev.file_keys(job)
        base = _base()
        grouped, other = [], []
        for name in names:
            col = dep_cols.get(name)
            if col is not None:
                if col.kind == "shared":
                    continue  # the same for everyone: no part of the key
                if col.kind == "list" and len({id(v) for v in col.values}) <= len(col.values) // 2:
                    grouped.append((name, col))
                else:
                    other.append((name, col))
            elif name == "d":
                return None
            elif name in keys:
                other.append((name, None))
            elif name not in base:
                return None  # unknown name: a per-file error anyway
        if not grouped:
            return None
        groups: dict = {}
        for k, ds in enumerate(files):
            key = []
            for name, col in grouped:
                v = col.value_for(ds)
                key.append(("err", k) if v is _MISSING or isinstance(v, Exception) else id(v))
            for name, col in other:
                v = col.value_for(ds) if col is not None else (
                    _file_value(ds, name))
                if v is _MISSING or isinstance(v, Exception):
                    key.append(("err", k))
                    continue
                try:
                    key.append(fileagg.group_key(v))
                except Exception:  # noqa: BLE001 - not comparable: this file on its own
                    key.append(("own", k))
            groups.setdefault(tuple(key), []).append(ds)
            if len(groups) > len(files) // 2:
                return None  # hardly any repetition: per file / batched as usual
        return list(groups.values())

    def _make_batches(self, job: Job, info, kind: str) -> None:
        ev, files, i = self.ev, self.files, self.i
        base = _base()
        dep_cols = {job.variables[j].name: job.columns.get(j) for j in job.deps[i]}
        keys = ev.file_keys(job)
        # fast: every input is known as a whole stacked array for exactly these files
        if not any(f in dep_cols or f in keys for f in info.funcs):
            specs, ok = {}, True
            for name in info.values:
                if name in dep_cols:
                    col = dep_cols[name]
                    hit = col.full_for(files, self.fp) if col is not None else None
                elif name in keys:
                    hit = stacks.lookup(("file", (name,)), files)
                elif name in base and name != "d":
                    continue  # the same for every file (pi, e, ...)
                else:
                    hit = None
                if hit is None:
                    ok = False
                    break
                arr, pytype = hit
                specs[name] = (arr, None, arr.shape[1:], pytype is not None)
            if ok and specs and self._batchable(specs, len(files), kind):
                batch = _Batch.prepare(job, i, files, specs, kind)
                if batch is not None:
                    self.batches.append(batch)
                    return
        # general: per-file values, grouped by shape
        groups: dict[tuple, tuple] = {}
        for k, ds in enumerate(files):
            if any(self._lookup(dep_cols, ds, f) is not _MISSING for f in info.funcs):
                self.single.append(ds)  # a function name is shadowed by a file key / variable
                continue
            values, kinds = {}, []
            for name in info.values:
                value = self._lookup(dep_cols, ds, name)
                if value is _MISSING:
                    if name in base:
                        continue
                    kinds = None  # NameError - reported per file
                    break
                kd = _kind(value)
                if kd is None:
                    kinds = None
                    break
                values[name] = value
                kinds.append((name,) + kd)
            if kinds is None:
                self.single.append(ds)
                continue
            group = groups.setdefault(tuple(kinds), ([], {}))
            group[0].append(ds)
            for name, value in values.items():
                group[1].setdefault(name, []).append(value)
        for kinds, (members, columns) in groups.items():
            specs = {}
            for name, col in columns.items():
                first = col[0]
                if type(first) in _PY_SCALAR_DTYPES:
                    specs[name] = (np.array(col, dtype=_PY_SCALAR_DTYPES[type(first)]), None, (), True)
                else:
                    full = heatmap_core.known_rows_view(col) if len(col) > 1 else None
                    specs[name] = (full, None if full is not None else col, np.shape(first), False)
            batch = None
            if self._batchable(specs, len(members), kind):
                batch = _Batch.prepare(job, i, members, specs, kind)
            if batch is not None:
                self.batches.append(batch)
            else:
                self.single += members

    @staticmethod
    def _lookup(dep_cols, ds, name):
        col = dep_cols.get(name)
        if col is not None:
            value = col.value_for(ds)
            if value is not _MISSING and not isinstance(value, Exception):
                return value
        data = ds.data
        if isinstance(data, dict) and name in data:
            return data[name]
        if name == "d":
            return data
        if name in FILE_NAMES:
            return file_name_value(ds, name)
        return _MISSING

    @staticmethod
    def _batchable(specs: dict, count: int, kind: str) -> bool:
        if kind == "forced":
            return count > 0
        arrays = [sp for sp in specs.values() if not sp[3]]
        scalars = [sp for sp in specs.values() if sp[3]]
        size = max((int(np.prod(sp[2])) for sp in arrays), default=0)
        dtypes = [(sp[0].dtype if sp[0] is not None else np.asarray(sp[1][0]).dtype) for sp in arrays]
        return bool(arrays and (count > 1 or size >= _BLOCK_VALUES)
                    and not (scalars and any(dt not in _SCALAR_SAFE_DTYPES for dt in dtypes)))

    # ---- results
    def finish(self, ev: Evaluator, job: Job) -> None:
        i, files = self.i, self.files
        if self.shared is not None:
            ns = dict(_base())
            ns.update(self.shared)
            try:
                value = evaluate(job.variables[i].expr, ns)
                col = Column(files, self.fp, shared=value)
            except Exception as e:  # noqa: BLE001 - shown to the user
                col = Column(files, self.fp, values=[e] * len(files))
            ev._set_column(job, i, col)
            ev._note_mode(job, i, "once (its inputs are the same for all files)")
            with job.lock:
                job.done += len(files)
            return
        if self.groups is not None:
            reps = [v for f in self.futures for v in (f.result() or [])]
            if len(self.groups) == 1:
                col = Column(files, self.fp, shared=reps[0])
            else:
                value_of = {}
                for members, value in zip(self.groups, reps):
                    for ds in members:
                        value_of[id(ds)] = value
                col = Column(files, self.fp, values=[value_of[id(ds)] for ds in files])
            ev._set_column(job, i, col)
            where = " - in helper processes" if self.in_processes else ""
            ev._note_mode(job, i, f"once per group of files with the same inputs ({len(self.groups)} groups){where}")
            with job.lock:
                job.done += len(files) - len(self.groups)
            return
        results = {}   # id(ds) -> value, for files not covered by one whole batch
        whole = None
        modes = []
        for b in self.batches:
            out = b.result()
            if out is None:
                if b.error is not None and job.variables[i].compute == "all_files":
                    for ds in b.files:
                        results[id(ds)] = b.error
                    modes.append("all files at once - failed")
                    continue
                for ds, v in zip(b.files, ev.eval_per_file(job, i, b.files)):
                    results[id(ds)] = v
                modes.append("per file")
                continue
            what = {"elementwise": "element-wise", "rows": "functions along rows",
                    "forced": "as written, on the stacked data"}[
                "forced" if job.variables[i].compute == "all_files" else ("rows" if b.code is not None else "elementwise")]
            modes.append(f"all files at once ({what})")
            if len(b.files) == len(files) and not self.single:
                whole = out
            else:
                for k, ds in enumerate(b.files):
                    v = out[k]
                    results[id(ds)] = v
        if self.single:
            done = [v for f in self.futures[len(self.futures) - len(self.single_parts):] for v in (f.result() or [])]
            for ds, v in zip(self.single, done):
                results[id(ds)] = v
            modes.append("per file, in helper processes" if self.in_processes else "per file")
        if whole is not None:
            col = Column(files, self.fp, stack=whole)
        else:
            col = Column.from_values(files, [results.get(id(ds), KeyError("not computed")) for ds in files], self.fp)
        ev._set_column(job, i, col)
        mode = modes[0] if len(set(modes)) == 1 else ", ".join(dict.fromkeys(modes)) + " (in groups)"
        ev._note_mode(job, i, mode or "per file")


class _AllNames:
    """For 'all files at once' without an analysable expression: every free name."""

    def __init__(self, expr: str):
        base = _base()
        names = list(dict.fromkeys(expression_names(expr)))
        self.values = names
        self.funcs = [n for n in names if callable(base.get(n))]
        self.values = [n for n in names if n not in self.funcs]
