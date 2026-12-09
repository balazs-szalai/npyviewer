"""Loading many files in the helper processes (procpool.py), straight into shared stacks.

Unpickling thousands of small dict files holds Python's lock, so threads read them
one at a time. Here every helper loads chunks of files in parallel, in two steps:

  1. "load": a helper reads a chunk and keeps it; it reports the stackable arrays
     (key path, shape, dtype - the same rule as datasets.consolidate).
  2. The main process makes one shared-memory array per (key path, shape, dtype)
     found in several files - the stacks consolidate() would make.
  3. "store": the helper that holds a chunk copies its arrays into their rows of
     those stacks and sends what is left (metadata, odd arrays) through the pipe.
     Each file then holds a view of its row, exactly as after consolidate().

So the arrays are copied once, in parallel, and never travel through a pipe.
"""

import threading
import time
from concurrent.futures.thread import ThreadPoolExecutor
from pathlib import Path

from . import procpool, shm
from .loader import BatchResult, LoadResult, load


def worth_it(n_files: int, opts) -> bool:
    pool = procpool.get_pool()
    return (pool is not None and pool.ready >= 2 and n_files >= 64 and not opts.mmap)


def load_many(paths, opts, indices=None, on_progress=None, cancelled=None, max_bytes: int = 16_000_000,
              min_files: int = 2, poll: float = 0.05) -> BatchResult:
    """Like loader.load_many(), in the helper processes; same-shaped arrays come back
    already stacked in shared memory (register them with datasets.consolidate)."""
    pool = procpool.get_pool()
    paths = [Path(p) for p in paths]
    indices = list(range(len(paths))) if indices is None else list(indices)
    batch = BatchResult([None] * len(paths), [], [])
    total = len(indices)
    if not indices:
        return batch
    workers = max(1, pool.ready)
    step = max(1, min(64, total // (workers * 8)))
    chunks = [indices[k:k + step] for k in range(0, total, step)]
    owner: dict[int, int] = {}       # chunk -> pid of the helper holding it
    leaves: dict[int, list] = {}     # file index -> [(path, shape, dtype)]
    info: dict[int, tuple] = {}      # file index -> (size, seconds)
    done = [0]
    lock = threading.Lock()
    stop = threading.Event()
    local: list[int] = []            # chunks to load here instead (a helper failed)

    def load_chunk(cid):
        if stop.is_set():
            return
        items = [(i, str(paths[i])) for i in chunks[cid]]
        try:
            reply = pool.call(("load", cid, items, opts.allow_pickle, opts.encoding, max_bytes))
        except Exception:  # noqa: BLE001 - this chunk then here
            with lock:
                local.append(cid)
                done[0] += len(items)
            return
        _, pid, report = reply
        with lock:
            owner[cid] = pid
            for i, status, payload in report:
                if status == "ok":
                    size, seconds, found = payload
                    info[i] = (size, seconds)
                    leaves[i] = found
                elif status == "pickle":
                    batch.need_pickle.append(i)
                else:
                    batch.errors.append((i, payload))
            done[0] += len(items)

    threads = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="npyprocload")
    try:
        futures = [threads.submit(load_chunk, cid) for cid in range(len(chunks))]
        while not all(f.done() for f in futures):
            time.sleep(poll)
            if on_progress is not None:
                on_progress(done[0], total)
            if cancelled is not None and cancelled():
                stop.set()
                batch.cancelled = True
        for f in futures:
            f.result()
        if batch.cancelled:
            for pid in set(owner.values()):
                try:
                    pool.call(("drop", None), pid=pid)
                except Exception:  # noqa: BLE001
                    pass
            return batch

        # 2. the stacks: one per (key path, shape, dtype) found in several files
        groups: dict[tuple, list] = {}
        for i in sorted(leaves):
            for path, shape, dtype in leaves[i]:
                groups.setdefault((path, shape, dtype), []).append(i)
        assign: dict[int, list] = {}
        for (path, shape, dtype), members in groups.items():
            if len(members) < min_files:
                continue
            block = shm.empty((len(members),) + tuple(shape), dtype, force=True)
            desc = shm.describe(block)
            if desc is None:  # no shared memory: these arrays come back through the pipe
                continue
            for row, i in enumerate(members):
                assign.setdefault(i, []).append((path, desc, row, block[row]))

        # 3. the helpers copy into the stacks and send the rest
        def store_chunk(cid):
            mine = {i: assign[i] for i in chunks[cid] if i in assign}
            send = {i: [(p, d, k) for p, d, k, _row in entries] for i, entries in mine.items()}
            rows = {i: [(p, row) for p, _d, _k, row in entries] for i, entries in mine.items()}
            pid = owner.get(cid)
            reply = None
            if pid is not None:
                try:
                    reply = pool.call(("store", cid, send), pid=pid)
                except Exception:  # noqa: BLE001
                    reply = None
            if reply is None or reply[0] != "stored":  # the helper is gone: read these files here
                return [(i, _load_here(paths[i], opts, rows.get(i, ()))) for i in chunks[cid] if i in info]
            out = []
            for i, data in reply[1]:
                for path, row in rows.get(i, ()):
                    if path == ():
                        data = row
                    else:
                        parent = data
                        for key in path[:-1]:
                            parent = parent[key]
                        parent[path[-1]] = row
                out.append((i, data))
            return out

        stored = list(threads.map(store_chunk, [cid for cid in range(len(chunks)) if cid in owner]))
        for part in stored:
            for i, data in part:
                if isinstance(data, Exception):
                    batch.errors.append((i, f"{type(data).__name__}: {data}"))
                    continue
                size, seconds = info[i]
                batch.results[i] = LoadResult(data=data, path=paths[i], size_bytes=size, seconds=seconds,
                                              used_pickle=opts.allow_pickle)
        for cid in local:  # chunks no helper could take
            for i in chunks[cid]:
                try:
                    batch.results[i] = load(paths[i], opts)
                except Exception as e:  # noqa: BLE001
                    from .loader import PickleRequired
                    if isinstance(e, PickleRequired):
                        batch.need_pickle.append(i)
                    else:
                        batch.errors.append((i, f"{type(e).__name__}: {e}"))
    finally:
        threads.shutdown(wait=False)
    batch.need_pickle.sort()
    batch.errors.sort()
    return batch


def _load_here(path, opts, rows):
    """Fallback: load one file in this process and put its arrays into their rows."""
    try:
        data = load(path, opts).data
    except Exception as e:  # noqa: BLE001
        return e
    for leaf_path, row in rows:
        if leaf_path == ():
            row[...] = data
            data = row
        else:
            parent = data
            for key in leaf_path[:-1]:
                parent = parent[key]
            row[...] = parent[leaf_path[-1]]
            parent[leaf_path[-1]] = row
    return data
