"""Arrays in shared memory, so helper processes can read and write them without copying.

    a = shm.empty((13000, 10000), np.float64)   # like np.empty - in shared memory if large
    desc = shm.describe(a[5:9])                 # small tuple: where the data is
    b = shm.attach(desc, cache)                 # in another process: the same memory

Each segment belongs to a _Block object; every array made from it (and every view
of those) keeps the block alive through `.base`, and when the last one is gone the
segment is closed (and, on POSIX, unlinked). So the memory lives exactly as long
as ordinary NumPy memory would.

Small arrays (below MIN_BYTES) are ordinary arrays: shared memory has a cost per
segment (a file mapping), and small data is cheap to send anyway.
"""

import os
import secrets
import sys
import threading
import weakref

import numpy as np

MIN_BYTES = 1 << 20     # smaller: ordinary memory
_LOCK = threading.Lock()
_STATS = {"segments": 0, "bytes": 0, "failed": 0}
ENABLED = True          # switched off if the OS refuses shared memory
_OWNED = weakref.WeakValueDictionary()  # name -> _Block of the segments this process created


def _shared_memory():
    from multiprocessing import shared_memory
    return shared_memory


class _Block:
    """Owner of one shared-memory segment (a buffer for np.ndarray(buffer=...))."""

    __slots__ = ("shm", "name", "size", "owner", "addr", "__weakref__")

    def __init__(self, shm, owner: bool):
        self.shm, self.name, self.size, self.owner = shm, shm.name, shm.size, owner
        probe = np.frombuffer(shm.buf, np.uint8, count=1)
        self.addr = probe.__array_interface__["data"][0]
        del probe
        if owner:
            _OWNED[self.name] = self

    def __buffer__(self, flags):
        return self.shm.buf

    def __release_buffer__(self, view):
        pass

    def __del__(self):
        try:
            self.shm.close()
        except Exception:  # noqa: BLE001 - nothing to do at that point
            pass
        if self.owner:
            with _LOCK:
                _STATS["segments"] -= 1
                _STATS["bytes"] -= self.size
            if os.name != "nt":
                try:
                    self.shm.unlink()
                except Exception:  # noqa: BLE001
                    pass


def _new_segment(nbytes: int):
    sm = _shared_memory()
    name = "npv_" + secrets.token_hex(8)
    kw = {"track": False} if sys.version_info >= (3, 13) else {}
    return sm.SharedMemory(name=name, create=True, size=max(int(nbytes), 1), **kw)


def empty(shape, dtype, force: bool = False) -> np.ndarray:
    """An uninitialised array; in shared memory if it is large (or force)."""
    global ENABLED
    dtype = np.dtype(dtype)
    shape = tuple(int(s) for s in (shape if isinstance(shape, (tuple, list)) else (shape,)))
    nbytes = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
    if not ENABLED or dtype.hasobject or (nbytes < MIN_BYTES and not force) or nbytes == 0:
        return np.empty(shape, dtype)
    try:
        block = _Block(_new_segment(nbytes), owner=True)
    except Exception:  # noqa: BLE001 - e.g. /dev/shm full: ordinary memory then
        with _LOCK:
            _STATS["failed"] += 1
            if _STATS["failed"] >= 3:
                ENABLED = False
        return np.empty(shape, dtype)
    with _LOCK:
        _STATS["segments"] += 1
        _STATS["bytes"] += block.size
    return np.ndarray(shape, dtype, buffer=block)


def block_of(arr):
    """The _Block an array's memory belongs to, or None."""
    base = arr
    while isinstance(base, np.ndarray):
        base = base.base
    return base if isinstance(base, _Block) else None


def describe(arr):
    """(segment name, offset, shape, strides, dtype) if the array is in shared memory, else None."""
    if type(arr) is not np.ndarray:
        return None
    block = block_of(arr)
    if block is None:
        return None
    offset = arr.__array_interface__["data"][0] - block.addr
    return (block.name, offset, arr.shape, arr.strides, arr.dtype.str)


def attach(desc, cache: dict) -> np.ndarray:
    """The array a describe() tuple stands for (in any process). `cache` keeps the
    attached segments of one task: {name: _Block}; drop it when the task is done."""
    name, offset, shape, strides, dtype = desc
    block = cache.get(name) or _OWNED.get(name)  # (our own segment: the same block, no second mapping)
    if block is None:
        sm = _shared_memory()
        kw = {"track": False} if sys.version_info >= (3, 13) else {}
        block = cache[name] = _Block(sm.SharedMemory(name=name, **kw), owner=False)
    return np.ndarray(shape, np.dtype(dtype), buffer=block, offset=offset, strides=strides)


def stats() -> dict:
    with _LOCK:
        return dict(_STATS)
