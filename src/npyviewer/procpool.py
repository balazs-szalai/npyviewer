"""Helper processes for computations Python's lock (the GIL) keeps on one core.

Threads already run NumPy's big array loops in parallel, but per-file Python work -
an expression evaluated file by file, a fit, a loop in a user function - holds the
GIL, so threads take turns. Processes each have their own interpreter.

Design (lean: standard library only):
  * N worker processes are started once ("spawn") and stay; each has a duplex pipe.
    A call sends one task and waits for its answer; the waiting thread does not
    hold the GIL, so one thread per busy worker is cheap.
  * Data does not travel through the pipe: arrays in shared memory (shm.py - the
    stacked file data, results of batched expressions, ...) are pickled as a short
    reference (segment name, offset, shape, strides, dtype) and the worker maps the
    same memory. Results of the same shape are written by the workers straight into
    one shared output array.
  * A task is a whole chunk of files, so the ~0.1 ms per message does not matter.
  * Cancelling: a shared counter holds the newest cancelled job; workers look at it
    between files.
  * A worker that dies (crash in user code) is replaced; its chunk is computed in
    the main process instead.
"""

import io
import os
import pickle
import threading
import time

import numpy as np

from . import shm

MIN_SHARED_BYTES = 2048  # arrays in shared memory at least this large travel as references
CONTROL_SLOTS = 16       # the ids of the last cancelled jobs (workers stop their work)


# ------------------------------------------------------------ pickling
class _Pickler(pickle.Pickler):
    def persistent_id(self, obj):
        if type(obj) is np.ndarray and obj.nbytes >= MIN_SHARED_BYTES:
            desc = shm.describe(obj)
            if desc is not None:
                return desc
        return None


class _Unpickler(pickle.Unpickler):
    def __init__(self, file, cache):
        super().__init__(file)
        self.cache = cache

    def persistent_load(self, pid):
        # the same array (same place) referenced several times stays one object: code that
        # tests identity (one value shared by all files of a group) works on this side too
        objs = self.__dict__.setdefault("_objs", {})
        key = (pid[0], pid[1], tuple(pid[2]), tuple(pid[3]), pid[4])
        arr = objs.get(key)
        if arr is None:
            arr = objs[key] = shm.attach(pid, self.cache)
        return arr


def dumps(obj) -> bytes:
    buf = io.BytesIO()
    _Pickler(buf, protocol=pickle.HIGHEST_PROTOCOL).dump(obj)
    return buf.getvalue()


def loads(data: bytes, cache: dict):
    return _Unpickler(io.BytesIO(data), cache).load()


class WorkerDied(RuntimeError):
    pass


# ------------------------------------------------------------ the worker process
_WRITTEN = "__npv_written__"  # marker: the value is in the output array
_CANCELLED = "__npv_cancelled__"


def _picklable_error(e: BaseException) -> Exception:
    try:
        pickle.loads(pickle.dumps(e))
        return e
    except Exception:  # noqa: BLE001
        return RuntimeError(f"{type(e).__name__}: {e}")


def _worker_main(conn, control_name: str) -> None:  # runs in the helper process
    watch_parent()
    from . import evaluation, expressions, loader, userscript  # noqa: F401 - imported now, not at the first task

    cache_control: dict = {}
    control = shm.attach((control_name, 0, (CONTROL_SLOTS,), (8,), "<i8"), cache_control)
    user_version = expressions.USER_VERSION
    held: dict = {}  # loaded files waiting to be stored (parallel loading: chunk id -> {index: data})
    while True:
        try:
            data = conn.recv_bytes()
        except (EOFError, OSError):
            break
        cache: dict = {}
        task = reply = None
        cpu0 = time.process_time()
        try:
            task = loads(data, cache)
            kind = task[0]
            if kind == "quit":
                break
            if kind == "ping":
                reply = ("ok", os.getpid())
            elif kind in ("load", "store", "drop"):
                reply = _loading(kind, task, held, cache)
            elif kind == "eval":
                (_, job_id, expr, version, source, inputs, stacks, per_file, out, start, n) = task
                if version != user_version:
                    names = userscript.run(source) if source else {}
                    expressions.set_user_namespace(names, version, source)
                    user_version = version
                if out is not None:  # the shared result array, by its explicit reference
                    out = shm.attach(out, cache)
                reply = ("done", _evaluate_chunk(control, job_id, expr, inputs, stacks, per_file, out, start, n),
                         time.process_time() - cpu0)
            else:
                reply = ("error", f"unknown task {kind!r}")
            try:
                out_bytes = dumps(reply)
            except Exception as e:  # noqa: BLE001 - e.g. a result that cannot be pickled
                out_bytes = dumps(("fallback", f"{type(e).__name__}: {e}"))
        except BaseException as e:  # noqa: BLE001 - reported to the main process
            out_bytes = dumps(("error", f"{type(e).__name__}: {e}"))
        task = reply = None
        cache.clear()
        try:
            conn.send_bytes(out_bytes)
        except (EOFError, OSError):
            break


def _evaluate_chunk(control, job_id, expr, inputs, stacks, per_file, out, start, n):
    """Evaluate `expr` for the files of a chunk. inputs: names the same for all files;
    stacks: {name: array, row k = file k}; per_file: [{name: value}] (may be None).
    out: shared array for results of its row shape and dtype (row start + k), or None."""
    from .evaluation import _base
    from .expressions import evaluate

    base = _base()
    results = []
    row_shape = out.shape[1:] if out is not None else None
    for k in range(n):
        if job_id in control:
            results.extend([_CANCELLED] * (n - k))
            break
        ns = dict(base)
        ns.update(inputs)
        for name, arr in stacks.items():
            ns[name] = arr[k]
        if per_file is not None:
            ns.update(per_file[k])
        try:
            value = evaluate(expr, ns)
        except Exception as e:  # noqa: BLE001 - shown to the user
            results.append(_picklable_error(e))
            continue
        if (out is not None and type(value) is np.ndarray and value.shape == row_shape
                and value.dtype == out.dtype):
            out[start + k] = value
            results.append(_WRITTEN)
        else:
            results.append(value)
    return results


def _leaf_parent(data, path):
    for key in path[:-1]:
        data = data[key]
    return data


def _loading(kind, task, held, cache):
    """Parallel loading in two steps (procload.py). "load": read the files of a chunk,
    keep them, report their stackable arrays; "store": copy those into the shared
    stacks the main process made, send the rest; "drop": forget held files."""
    from .datasets import _numeric_leaves
    from .loader import LoadOptions, PickleRequired, load

    if kind == "drop":
        for cid in (task[1] if task[1] is not None else list(held)):
            held.pop(cid, None)
        return ("dropped",)
    if kind == "load":
        _, cid, items, allow_pickle, encoding, max_bytes = task
        opts = LoadOptions(allow_pickle=allow_pickle, mmap=False, encoding=encoding)
        files, report = {}, []
        for i, path in items:
            try:
                r = load(path, opts)
            except PickleRequired:
                report.append((i, "pickle", None))
                continue
            except Exception as e:  # noqa: BLE001 - reported to the user
                report.append((i, "error", f"{type(e).__name__}: {e}"))
                continue
            data = r.data
            leaves = []
            if type(data) is np.ndarray:
                if data.dtype.kind in "biufc" and data.size and data.nbytes <= max_bytes:
                    leaves.append(((), data.shape, data.dtype.str))
            else:
                leaves = [(path_, a.shape, a.dtype.str) for path_, _p, _k, a in _numeric_leaves(data)
                          if a.nbytes <= max_bytes]
            files[i] = data
            report.append((i, "ok", (r.size_bytes, r.seconds, leaves)))
        held[cid] = files
        return ("loaded", os.getpid(), report)
    # store
    _, cid, assign = task
    files = held.pop(cid, None)
    if files is None:
        return ("lost",)
    out = []
    stacks = {}
    for i, data in files.items():
        for path_, desc, k in assign.get(i, ()):
            # the stack by its explicit reference: never a copy (a small stack would otherwise be
            # pickled by value, and the values written into that copy would be lost)
            if desc not in stacks:
                stacks[desc] = shm.attach(desc, cache)
            row = stacks[desc][k]
            if path_ == ():
                row[...] = data
                data = None
            else:
                parent = _leaf_parent(data, path_)
                row[...] = parent[path_[-1]]
                parent[path_[-1]] = None  # the main process puts the row there
        out.append((i, data))
    files.clear()
    return ("stored", out)


# ------------------------------------------------------------ the pool (main process)
def stop_workers(processes, conns=(), wait: float = 1.0) -> None:
    """Quit, wait (all together, not one after another), terminate, kill."""
    for c in conns:
        try:
            c.send_bytes(dumps(("quit",)))
        except Exception:  # noqa: BLE001 - busy or gone
            pass
    end = time.monotonic() + wait
    for p in processes:
        p.join(max(0.0, end - time.monotonic()))
    alive = [p for p in processes if p.is_alive()]
    for p in alive:
        try:
            p.terminate()
        except Exception:  # noqa: BLE001
            pass
    for p in alive:
        p.join(0.5)
        if p.is_alive():
            try:
                p.kill()
            except Exception:  # noqa: BLE001
                pass
    for c in conns:
        try:
            c.close()
        except Exception:  # noqa: BLE001
            pass


def watch_parent(interval: float = 0.5) -> None:
    """In a helper process: end it when the program that started it is gone (closed,
    crashed or killed) - even in the middle of a long task."""
    import multiprocessing as mp
    parent = mp.parent_process()
    if parent is None:
        return

    def run():
        while True:
            time.sleep(interval)
            try:
                alive = parent.is_alive()
            except Exception:  # noqa: BLE001
                alive = False
            if not alive:
                os._exit(0)
    threading.Thread(target=run, daemon=True, name="npyviewer-watch-parent").start()


class _Worker:
    def __init__(self, process, conn):
        self.process, self.conn = process, conn
        self.pid = process.pid


class Pool:
    """Helper processes; start() returns at once, workers join as they come up."""

    def __init__(self, size: int):
        self.size = max(0, int(size))
        self._idle: list[_Worker] = []
        self._all: list[_Worker] = []
        self._cond = threading.Condition()
        self._closed = False
        self._control = shm.empty((CONTROL_SLOTS,), np.int64, force=True)
        self._control[:] = -1
        self._next_slot = 0
        self.started = threading.Event()  # at least one worker is ready
        self.cpu_seconds = 0.0

    # ---- lifecycle
    def start(self) -> None:
        if self.size and shm.block_of(self._control) is not None:
            threading.Thread(target=self._start_all, name="npyprocs", daemon=True).start()

    def _spawn(self):
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        parent, child = ctx.Pipe(duplex=True)
        name = shm.describe(self._control)[0]
        p = ctx.Process(target=_worker_main, args=(child, name), daemon=True, name="npyviewer-helper")
        p.start()
        child.close()
        w = _Worker(p, parent)
        w.conn.send_bytes(dumps(("ping",)))
        if not w.conn.poll(120):
            raise WorkerDied("helper process did not start")
        loads(w.conn.recv_bytes(), {})
        return w

    def _start_all(self) -> None:
        threads = [threading.Thread(target=self._add_one, daemon=True) for _ in range(self.size)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    def _add_one(self) -> None:
        try:
            w = self._spawn()
        except Exception:  # noqa: BLE001 - fewer helpers then
            return
        with self._cond:
            if self._closed:
                self._stop(w)
                return
            self._all.append(w)
            self._idle.append(w)
            self.started.set()
            self._cond.notify_all()

    @staticmethod
    def _stop(w: _Worker) -> None:
        try:
            w.conn.send_bytes(dumps(("quit",)))
        except Exception:  # noqa: BLE001
            pass
        w.process.join(0.5)
        if w.process.is_alive():
            w.process.terminate()

    def close(self, wait: float = 1.0) -> None:
        """Stop all helpers: ask them to quit, give them `wait` seconds together, then end
        the rest (busy ones, or ones the OS is paging back in) at once."""
        with self._cond:
            self._closed = True
            workers = list(self._all)
            self._all.clear()
            self._idle.clear()
            self._cond.notify_all()
        stop_workers([w.process for w in workers], [w.conn for w in workers], wait)

    @property
    def ready(self) -> int:
        with self._cond:
            return len(self._all)

    # ---- work
    def cancel(self, job_id: int) -> None:
        """Workers stop working for this job (between files)."""
        with self._cond:
            self._control[self._next_slot % CONTROL_SLOTS] = int(job_id)
            self._next_slot += 1

    def call(self, task, pid: int | None = None, wait: bool = True):
        """Send a task to an idle worker (the one with this pid, if given) and wait for
        its reply (decoded). wait=False: None at once if no worker is idle."""
        with self._cond:
            while True:
                if self._closed or not self._all:
                    raise WorkerDied("no helper process")
                if pid is None and self._idle:
                    w = self._idle.pop()
                    break
                if not wait and pid is None:
                    return None
                if pid is not None:
                    if not any(x.pid == pid for x in self._all):
                        raise WorkerDied("that helper process ended")
                    w = next((x for x in self._idle if x.pid == pid), None)
                    if w is not None:
                        self._idle.remove(w)
                        break
                self._cond.wait()
        try:
            data = dumps(task)  # may raise: the caller then computes it itself
        except BaseException:
            with self._cond:
                self._idle.append(w)
                self._cond.notify_all()
            raise
        try:
            w.conn.send_bytes(data)
            reply_bytes = w.conn.recv_bytes()
        except (EOFError, OSError) as e:
            with self._cond:
                if w in self._all:
                    self._all.remove(w)
            threading.Thread(target=self._add_one, daemon=True).start()  # a replacement
            raise WorkerDied(f"helper process ended ({e})") from None
        try:
            reply = loads(reply_bytes, {})
        finally:
            with self._cond:
                if not self._closed:
                    self._idle.append(w)
                    self._cond.notify_all()
        if reply[0] == "done" and len(reply) > 2:
            self.cpu_seconds += reply[2]
        return reply


_POOL: Pool | None = None
_POOL_LOCK = threading.Lock()


def get_pool() -> Pool | None:
    return _POOL


def configure(size: int) -> Pool | None:
    """Start (or resize) the helper processes; 0 switches them off."""
    global _POOL
    with _POOL_LOCK:
        if _POOL is not None and _POOL.size == size:
            return _POOL
        old, _POOL = _POOL, (Pool(size) if size > 0 else None)
        if _POOL is not None:
            _POOL.start()
    if old is not None:
        threading.Thread(target=old.close, daemon=True).start()
    return _POOL


def shutdown() -> None:
    global _POOL
    with _POOL_LOCK:
        old, _POOL = _POOL, None
    if old is not None:
        old.close()


def auto_size() -> int:
    """All cores but one (the main process keeps the window and the coordination)."""
    return max(0, (os.cpu_count() or 1) - 1)


