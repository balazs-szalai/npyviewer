"""Computing the plot variables: cached, and in parallel on a thread pool.

* Caching - every computed value is stored per file under a key made of the
  variable's definition (key path or expression text) and the keys of the
  variables it uses. Changing a role, a subplot, a style or a figure option
  therefore recomputes nothing; editing an expression recomputes only it and
  the expressions that use it.
* Batched - an element-wise expression (arithmetic, ufuncs, ...; see
  expressions.elementwise) is evaluated once for all files whose inputs have
  the same shapes, on the inputs stacked into one array (one row per file);
  each file gets its row. With many small files this removes the per-file
  Python overhead, which no number of threads can hide. Inputs that were
  stacked when loading (datasets.consolidate) or by an earlier batched
  expression are used without copying.
* Parallel - the work of a variable is split into chunks of files (or of
  stacked rows) computed by a pool of threads. Threads (not processes) share
  the data without copying, and NumPy releases the interpreter lock during its
  heavy work, so big chunks use many cores. Variables that do not depend on
  each other are computed at the same time.

Semantics are those of plotspec.evaluate_all: an expression sees the variables
above it, the top-level keys of the file, d (the whole file) and NumPy.
"""

import keyword
import os
import threading
import time
from typing import Any

from concurrent.futures.thread import ThreadPoolExecutor

import numpy as np

from . import heatmap_core
from .datapath import resolve
from .expressions import (base_namespace, elementwise, evaluate, evaluate_code, evaluate_fast,
                          expression_names, rowwise, rowwise_code)
from .plotspec import Variable

_BASE: dict | None = None
_MISSING = object()


def _base() -> dict:
    global _BASE
    if _BASE is None:
        _BASE = base_namespace()
    return _BASE


def signatures(variables: list[Variable]) -> list[tuple]:
    """Cache key of every variable: its definition + the keys of what it uses."""
    sigs, by_name = [], {}
    for v in variables:
        if v.is_expr:
            used = sorted({n for n in expression_names(v.expr) if n in by_name})
            sig = ("expr", v.expr, tuple((n, by_name[n]) for n in used))
        else:
            sig = ("path", v.path)
        sigs.append(sig)
        by_name[v.name] = sig
    return sigs


def dependencies(variables: list[Variable]) -> list[list[int]]:
    """For every variable, the indices of the variables above it that it uses."""
    deps, latest = [], {}
    for i, v in enumerate(variables):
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


class Cancelled(Exception):
    """Raised inside background work when it was cancelled."""


class Job:
    """One request: compute the variables for some files (cache misses only)."""

    def __init__(self, variables: list[Variable], datasets: list, prune: bool = False):
        self.prune = prune  # forget cached values the setup no longer uses (figure jobs only)
        self.variables = list(variables)
        self.datasets = list(datasets)
        self.sigs = signatures(self.variables)
        self.deps = dependencies(self.variables)
        self.total = 0
        self.done = 0
        self.cancelled = False
        self.lock = threading.Lock()
        self.finished = threading.Event()
        self.cpu_seconds = 0.0  # CPU time used by all worker threads (-> how many cores were busy)

    @property
    def is_finished(self) -> bool:
        return self.finished.is_set()

    def values(self, ds) -> dict[str, Any]:
        """{variable name: value or Exception} for a file (after the job is done)."""
        cache = ds.cache
        return {v.name: cache.get(sig, KeyError("not computed")) for v, sig in zip(self.variables, self.sigs)}


_PY_SCALAR_DTYPES = {bool: np.bool_, int: np.int64, float: np.float64, complex: np.complex128}
_SCALAR_SAFE_DTYPES = (np.dtype(np.float64), np.dtype(np.complex128), np.dtype(np.int64))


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
    """Split range(n) into `parts` consecutive pieces (deterministic, so the
    pieces of successive batched expressions line up and need no copying)."""
    parts = max(1, min(parts, n))
    cuts = [round(i * n / parts) for i in range(parts + 1)]
    return [(a, b) for a, b in zip(cuts, cuts[1:]) if b > a]


_BLOCK_VALUES = 1 << 19  # values per block (~4 MB of float64): fits the CPU caches


def _stacked_view(rows):
    """The rows as one array without copying, or None if that is not possible."""
    return heatmap_core.known_rows_view(rows) if len(rows) > 1 else None


class _Batch:
    """One element-wise expression for a group of files with equally shaped inputs.

    The inputs are seen as arrays with one row per file (without copying when they
    are rows of one array, as after loading or after an earlier batch). The result
    array is allocated once; blocks of rows - or, for very long rows, pieces of the
    last axis - are computed by the pool's threads and written into it. Small
    blocks keep the intermediate results in the CPU caches and spread the work
    evenly over the threads. Each file gets a view of its row of the result.
    """

    @classmethod
    def prepare(cls, job: Job, i: int, files: list, columns: dict, views: dict,
                rows_mode: bool = False) -> "_Batch | None":
        self = cls()
        self.i, self.expr, self.sig, self.files = i, job.variables[i].expr, job.sigs[i], files
        self.failed = False
        self.code, self.scalar_result = None, False
        n = len(files)
        first = {name: col[0] for name, col in columns.items()}
        shapes = {name: np.shape(v) for name, v in first.items()}
        k = max(len(sh) for sh in shapes.values())
        if rows_mode:  # functions along the rows: 1-D arrays (or numbers) per file only
            if n < 2 or k != 1 or any(len(sh) > 1 for sh in shapes.values()):
                return None
            compiled = rowwise_code(self.expr, tuple(sorted((name, len(sh)) for name, sh in shapes.items())))
            if compiled is None:
                return None
            self.code, rank = compiled
            self.scalar_result = rank == 0
            row_shape = None
        else:
            try:
                row_shape = np.broadcast_shapes(*shapes.values())
            except ValueError:
                return None
        self.inputs = {}  # name -> (full array or None, rows, shape for one row with leading axis)
        for name, value in first.items():
            sh = (1,) * (k - len(shapes[name])) + shapes[name]
            if type(value) in _PY_SCALAR_DTYPES:
                full = np.array(columns[name], dtype=_PY_SCALAR_DTYPES[type(value)])
                self.inputs[name] = (full.reshape((n,) + sh), None, sh)
                continue
            rows = columns[name]
            full = views[name] if name in views else _stacked_view(rows)
            self.inputs[name] = (None if full is None else full.reshape((n,) + sh), rows, sh)
        if rows_mode:
            # probe with the first file: the result's length and type
            try:
                probe = self._evaluate(0, 1, None)
                if type(probe) is not np.ndarray or probe.ndim != 2 or probe.shape[0] != 1 or (
                        self.scalar_result and probe.shape[1] != 1):
                    return None
            except Exception:  # noqa: BLE001 - computed per file instead
                return None
            self.shape = (n, probe.shape[1])
            longest = max([probe.shape[1]] + [sh[0] for sh in shapes.values() if sh])
            row_shape = (longest,)
        else:
            self.shape = (n,) + row_shape
            # a tiny probe: is it really element-wise here, and what type is the result?
            try:
                probe = self._evaluate(0, 1, slice(0, 2) if row_shape else None)
                want = (1,) + row_shape[:-1] + ((min(2, row_shape[-1]),) if row_shape else ())
                if type(probe) is not np.ndarray or probe.shape != want:
                    return None
            except Exception:  # noqa: BLE001 - computed per file instead
                return None
        self.out = np.empty(self.shape, dtype=probe.dtype)
        per_row = int(np.prod(row_shape)) if row_shape else 1
        self.blocks = []
        if per_row <= _BLOCK_VALUES or not row_shape or rows_mode:  # row functions: whole rows only
            step = max(1, _BLOCK_VALUES // max(per_row, 1))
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
                    last = c == cuts[-1]
                    self.blocks.append(((a, a + 1, slice(c, min(length, c + width))), 1 if last else 0))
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
        return evaluate_fast(self.expr, local)

    def run_block(self, job: Job, block) -> None:
        if self.failed or job.cancelled:
            return
        a, b, cols = block
        target = self.out[a:b] if cols is None else self.out[a:b, ..., cols]
        try:
            result = self._evaluate(a, b, cols)
            if type(result) is not np.ndarray or result.shape != target.shape or result.dtype != target.dtype:
                raise ValueError("not element-wise after all")
            target[...] = result
        except Exception:  # noqa: BLE001 - the whole group is then computed per file
            self.failed = True

    def finish(self, evaluator, job: Job) -> None:
        if job.cancelled:
            return
        files = self.files
        if self.failed:
            evaluator._expr_chunk(job, self.i, files)
            return
        out, sig = self.out, self.sig
        if self.scalar_result:  # one number per file (column 0), a NumPy scalar as per file
            column = out[:, 0]
            for row, ds in enumerate(files):
                ds.cache[sig] = column[row]
            return
        rows = [out[row] for row in range(len(files))]  # views (NumPy scalars for 0-d, as per file)
        for ds, value in zip(files, rows):
            ds.cache[sig] = value
        if out.ndim > 1:
            heatmap_core.register_rows(out, rows)


class Evaluator:
    def __init__(self, workers: int = 0):
        self.workers = 0
        self.pool: ThreadPoolExecutor | None = None
        self.set_workers(workers)
        self._inflight: dict[tuple, list] = {}  # signature -> [(ids of files, Event)] being computed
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

    # ------------------------------------------------------------------ jobs
    def start(self, variables: list[Variable], datasets: list, prune: bool = False) -> Job:
        """Start computing what is missing; returns at once (job.is_finished tells).

        prune: afterwards forget cached values that neither this nor the previous
        setup uses (only for the figure's own jobs, never for helper computations).
        """
        job = Job(variables, datasets, prune)
        missing = {}
        for i, sig in enumerate(job.sigs):
            files = [ds for ds in job.datasets if sig not in ds.cache]
            if files:
                missing[i] = files
        job.total = sum(len(f) for f in missing.values())
        if job.total == 0:
            self._finish(job)
            return job
        # levels: a variable can be computed once the variables it uses are there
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

    def compute(self, variables: list[Variable], datasets: list) -> Job:
        """Like start(), but waits until everything is computed."""
        job = self.start(variables, datasets)
        job.finished.wait()
        return job

    def try_expression(self, upto: list[Variable], expr: str, ds) -> Any:
        """Value (or Exception) of a new expression after the variables `upto`, for one file."""
        job = self.compute(upto, [ds] if ds is not None else [])
        ns = file_namespace(ds.data if ds is not None else None)
        if ds is not None:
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
        except Exception as e:  # noqa: BLE001 - a bug must not leave the job hanging
            import traceback
            traceback.print_exc()
            for stage in plan:  # report it where values are missing
                for i, files in stage:
                    for ds in files:
                        ds.cache.setdefault(job.sigs[i], RuntimeError(f"internal error: {e}"))
        finally:
            self._finish(job)

    def _run_stage(self, job: Job, stage: list) -> None:
        pending = {i: list(files) for i, files in stage}
        for _round in range(1000):
            if not pending or job.cancelled:
                return
            futures, batches, claimed, others, mine_count = [], [], [], set(), {}
            for i, files in pending.items():
                sig = job.sigs[i]
                event = threading.Event()
                ids = {id(ds) for ds in files if sig not in ds.cache}
                with self._inflight_lock:  # values another job is computing: wait for them
                    entries = self._inflight.setdefault(sig, [])
                    for other_ids, other in entries:
                        overlap = ids & other_ids
                        if overlap:
                            ids -= overlap
                            others.add(other)
                    claim = (ids, event)
                    entries.append(claim)
                mine = [ds for ds in files if id(ds) in ids]
                claimed.append((sig, claim))
                mine_count[i] = len(mine)
                if mine:
                    f, b = self._submit(job, i, mine)
                    futures += f
                    batches += b
            for f in futures:
                f.result()
            for batch in batches:  # results -> the files (or per file, if a block failed)
                batch.finish(self, job)
            with self._inflight_lock:
                for sig, claim in claimed:
                    entries = self._inflight.get(sig, [])
                    if claim in entries:
                        entries.remove(claim)
                    if not entries:
                        self._inflight.pop(sig, None)
            for _sig, (_ids, event) in claimed:
                event.set()
            for event in others:
                while not event.wait(0.1):
                    if job.cancelled:
                        return
            still = {}
            for i, files in pending.items():
                sig = job.sigs[i]
                left = [ds for ds in files if sig not in ds.cache]
                with job.lock:  # values computed by another job count as done here
                    job.done += max(0, len(files) - len(left) - mine_count.get(i, 0))
                if left:
                    still[i] = left
            pending = still

    def _submit(self, job: Job, i: int, files: list) -> tuple[list, list]:
        """(futures, batches) computing variable i for the files."""
        var = job.variables[i]
        parts = self.workers
        if not var.is_expr:
            return [self.pool.submit(self._task, job, self._path_chunk, len(files[a:b]), i, files[a:b])
                    for a, b in _bounds(len(files), parts * 4)], []
        futures, batches, single = [], [], files
        info, rows_mode = elementwise(var.expr), False
        if info is None and len(files) > 1:
            info, rows_mode = rowwise(var.expr), True
        if info is not None:
            groups, single = self._batch_groups(job, i, info, files)
            for members, columns, views in groups:
                batch = _Batch.prepare(job, i, members, columns, views, rows_mode)
                if batch is None:
                    single = single + members
                    continue
                batches.append(batch)
                futures += [self.pool.submit(self._task, job, batch.run_block, count, block)
                            for block, count in batch.blocks]
        futures += [self.pool.submit(self._task, job, self._expr_chunk, len(single[a:b]), i, single[a:b])
                    for a, b in _bounds(len(single), parts * 4)]
        return futures, batches

    def _task(self, job: Job, fn, count: int, *args) -> None:
        if job.cancelled:
            return
        cpu = time.thread_time()
        try:
            fn(job, *args)
        finally:
            used = time.thread_time() - cpu
            with job.lock:
                job.cpu_seconds += used
                job.done += count

    # ---------------------------------------------------------------- kinds
    def _path_chunk(self, job: Job, i: int, files: list) -> None:
        path, sig = job.variables[i].path, job.sigs[i]
        for ds in files:
            try:
                if ds.data is None:
                    raise ValueError("no file loaded")
                value = resolve(ds.data, path)
            except Exception as e:  # noqa: BLE001 - shown to the user
                value = e
            ds.cache[sig] = value

    def _locals(self, job: Job, i: int, ds) -> dict:
        """Per-file names an expression sees: d, the file's top-level keys (they win
        over d, as in evaluate_all), then the variables it uses (failed ones are left
        out)."""
        data = ds.data
        local = {"d": data}
        if isinstance(data, dict):
            for k, v in data.items():
                if isinstance(k, str) and k.isidentifier() and not keyword.iskeyword(k):
                    local[k] = v
        for j in job.deps[i]:
            value = ds.cache.get(job.sigs[j], _MISSING)
            if value is not _MISSING and not isinstance(value, Exception):
                local[job.variables[j].name] = value
        return local

    def _expr_chunk(self, job: Job, i: int, files: list) -> None:
        expr, sig = job.variables[i].expr, job.sigs[i]
        for ds in files:
            if job.cancelled:
                return
            ns = dict(_base())
            ns.update(self._locals(job, i, ds))
            try:
                value = evaluate(expr, ns)
            except Exception as e:  # noqa: BLE001 - shown to the user
                value = e
            ds.cache[sig] = value

    def _batch_groups(self, job: Job, i: int, info, files: list):
        """Groups of files whose inputs have the same shapes/types, as
        (files, {name: [value per file]}); the rest is computed per file.

        Fast path: every input is, for all files, a row of one stacked array (or a
        Python number of one type) - recognised with a few list operations.
        """
        base = _base()
        dep_sigs = {job.variables[j].name: job.sigs[j] for j in job.deps[i]}

        def column(name):  # the values of a name for all files (_MISSING where not found)
            sig = dep_sigs.get(name)
            if sig is not None:
                col = [ds.cache.get(sig, _MISSING) for ds in files]
                if not any(v is _MISSING or isinstance(v, Exception) for v in col):
                    return col
            return [self._lookup(ds, name, dep_sigs) for ds in files]

        shadowed = any(self._lookup(ds, name, dep_sigs) is not _MISSING
                       for name in info.funcs for ds in files)
        if not shadowed and len(files) > 1:
            columns, views, uniform = {}, {}, True
            for name in info.values:
                col = column(name)
                if all(v is _MISSING for v in col) and name in base:
                    continue  # the same for every file (pi, e, ...)
                first = col[0]
                t = type(first)
                if t is np.ndarray:
                    view = heatmap_core.known_rows_view(col)
                    if view is None:
                        uniform = False
                        break
                    columns[name] = col
                    views[name] = view
                elif ((t in (float, complex, bool) or (isinstance(first, np.generic) and first.dtype.kind in "biufc"))
                      and all(type(v) is t for v in col)):
                    columns[name] = col
                elif t is int and all(type(v) is int and abs(v) < 2**31 for v in col):
                    columns[name] = col
                else:
                    uniform = False
                    break
            if uniform and self._batchable([(name,) + _kind(c[0]) for name, c in columns.items()], len(files)):
                return [(files, columns, views)], []

        # general case: file by file
        groups: dict[tuple, tuple] = {}
        single = []
        for ds in files:
            if any(self._lookup(ds, name, dep_sigs) is not _MISSING for name in info.funcs):
                single.append(ds)  # a function name is shadowed by a file key / variable
                continue
            values, kinds = {}, []
            for name in info.values:
                value = self._lookup(ds, name, dep_sigs)
                if value is _MISSING:
                    if name in base:
                        continue
                    kinds = None  # NameError - reported per file
                    break
                kind = _kind(value)
                if kind is None:
                    kinds = None
                    break
                values[name] = value
                kinds.append((name,) + kind)
            if kinds is None:
                single.append(ds)
                continue
            group = groups.setdefault(tuple(kinds), ([], {}))
            group[0].append(ds)
            for name, value in values.items():
                group[1].setdefault(name, []).append(value)
        out = []
        for kinds, (members, columns) in groups.items():
            if self._batchable(kinds, len(members)):
                out.append((members, columns, {}))
            else:
                single += members
        return out, single

    @staticmethod
    def _lookup(ds, name, dep_sigs):
        """The per-file value of a name (variable, else file key, else d), or _MISSING."""
        sig = dep_sigs.get(name)
        if sig is not None:
            value = ds.cache.get(sig, _MISSING)
            if value is not _MISSING and not isinstance(value, Exception):
                return value
        data = ds.data
        if isinstance(data, dict) and name in data:
            return data[name]
        if name == "d":
            return data
        return _MISSING

    @staticmethod
    def _batchable(kinds, count: int) -> bool:
        arrays = [k for k in kinds if k[1] == "a"]
        scalars = [k for k in kinds if k[1] == "p"]
        size = max((int(np.prod(k[2])) for k in arrays), default=0)
        return bool(arrays and (count > 1 or size >= _BLOCK_VALUES)
                    and not (scalars and any(k[3] not in _SCALAR_SAFE_DTYPES for k in arrays)))

    def _finish(self, job: Job) -> None:
        if job.prune and not job.cancelled:
            keep = set(job.sigs)
            for ds in job.datasets:  # forget values no current or previous setup uses
                prev = getattr(ds, "cache_previous", set())
                for sig in list(ds.cache):
                    if sig not in keep and sig not in prev:
                        ds.cache.pop(sig, None)
                ds.cache_previous = keep
        job.finished_at = time.perf_counter()
        job.finished.set()
