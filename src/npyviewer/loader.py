"""Loading .npy / .npz files into plain Python / NumPy objects."""

import threading
import time
from concurrent.futures import FIRST_COMPLETED, wait
# From the module that defines it: since Python 3.15, concurrent.futures itself
# only has a *lazy* import of ThreadPoolExecutor, which some builds hand out
# unresolved ("lazy import object is not callable").
from concurrent.futures.thread import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


class PickleRequired(Exception):
    """The file contains pickled objects but allow_pickle was False."""


@dataclass
class LoadOptions:
    allow_pickle: bool = False
    mmap: bool = False
    encoding: str = "ASCII"


@dataclass
class LoadResult:
    data: Any
    path: Path
    size_bytes: int
    seconds: float
    used_pickle: bool


def _unwrap(obj):
    # np.save(dict) stores a 0-d object array; give back the dict itself.
    if isinstance(obj, np.ndarray) and obj.dtype == object and obj.shape == ():
        return obj.item()
    return obj


def _np_load(path: Path, opts: LoadOptions, mmap: bool):
    obj = np.load(
        path,
        allow_pickle=opts.allow_pickle,
        mmap_mode="r" if mmap else None,
        encoding=opts.encoding,
    )
    if isinstance(obj, np.lib.npyio.NpzFile):
        with obj:
            return {k: _unwrap(obj[k]) for k in obj.files}
    return _unwrap(obj)


def load(path, opts: LoadOptions) -> LoadResult:
    path = Path(path)
    t0 = time.perf_counter()
    try:
        try:
            data = _np_load(path, opts, opts.mmap)
        except ValueError as e:
            # Object arrays cannot be memory-mapped; fall back to a normal load.
            if opts.mmap and "memory-mapped" in str(e):
                data = _np_load(path, opts, False)
            else:
                raise
    except ValueError as e:
        if not opts.allow_pickle and "allow_pickle" in str(e):
            raise PickleRequired(str(e)) from e
        raise
    return LoadResult(
        data=data,
        path=path,
        size_bytes=path.stat().st_size,
        seconds=time.perf_counter() - t0,
        used_pickle=opts.allow_pickle,
    )


# ------------------------------------------------------- many files at once ---
@dataclass
class BatchResult:
    results: list           # LoadResult or None, in the order of the paths
    need_pickle: list[int]  # indices of files that contain pickled objects (not loaded)
    errors: list[tuple[int, str]]
    cancelled: bool = False


def load_many(paths, opts: LoadOptions, workers: int = 8, indices=None,
              on_progress=None, cancelled=None, poll: float = 0.05) -> BatchResult:
    """Load files with a pool of threads (reading files releases the GIL, so this
    overlaps the waiting - a big gain on network / ssh-mounted folders).

    indices: which of `paths` to load (default: all). on_progress(done, total) and
    cancelled() -> bool are called from the calling thread between polls, so they
    may update a GUI. Files needing pickle while opts.allow_pickle is False are
    reported in need_pickle (NumPy notices that after reading the header).
    """
    paths = [Path(p) for p in paths]
    indices = list(range(len(paths))) if indices is None else list(indices)
    batch = BatchResult([None] * len(paths), [], [])
    total = len(indices)
    if not indices:
        return batch
    workers = max(1, int(workers))
    # files in small groups per task: waiting on 13 000 single futures costs more than loading them
    step = max(1, min(64, total // (workers * 8)))
    groups = [indices[k:k + step] for k in range(0, total, step)]
    counter = [0]
    lock = threading.Lock()
    stop = threading.Event()

    def load_group(group):
        out = []
        for i in group:
            if stop.is_set():
                break
            try:
                out.append((i, load(paths[i], opts), None))
            except PickleRequired:
                out.append((i, None, "pickle"))
            except Exception as e:  # noqa: BLE001 - reported to the user
                out.append((i, None, f"{type(e).__name__}: {e}"))
            with lock:
                counter[0] += 1
        return out

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="npyload") as pool:
        pending = {pool.submit(load_group, g) for g in groups}
        while pending:
            finished, pending = wait(pending, timeout=poll, return_when=FIRST_COMPLETED)
            for f in finished:
                for i, result, error in f.result():
                    if error is None:
                        batch.results[i] = result
                    elif error == "pickle":
                        batch.need_pickle.append(i)
                    else:
                        batch.errors.append((i, error))
            if on_progress is not None:
                on_progress(counter[0], total)
            if cancelled is not None and cancelled():
                stop.set()
                for f in pending:
                    f.cancel()  # not started yet; running ones stop after their current file
                for f in pending:
                    if not f.cancelled():
                        for i, result, error in f.result():
                            if error is None:
                                batch.results[i] = result
                batch.cancelled = True
                break
    batch.need_pickle.sort()
    return batch
