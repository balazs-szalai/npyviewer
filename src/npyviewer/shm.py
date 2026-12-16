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

Memory limit (configure_spill, Settings -> Memory limit): once this process's shared
memory reaches the limit, further large arrays are made as files in a spill folder
(a fast SSD), mapped into memory: they work exactly like the others (also in the helper
processes, by reference), but the operating system keeps only the parts in use in RAM
and writes the rest to the file instead of to its swap. Without a limit nothing changes.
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
_SPILL = {"limit": 0, "folder": None}   # configure_spill()
_DISK = {"files": 0, "bytes": 0}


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


class _FileBlock:
    """Like _Block, for an array kept in a file of the spill folder (memory-mapped).
    The file is deleted when the last array using it is gone."""

    __slots__ = ("mm", "f", "path", "name", "size", "owner", "addr", "__weakref__")

    def __init__(self, path: str, nbytes: int, owner: bool):
        import mmap
        self.path, self.owner = path, owner
        self.name = "file:" + path
        if owner:
            self.f = open(path, "w+b")  # noqa: SIM115 - kept open as long as the mapping
            self.f.truncate(max(int(nbytes), 1))
        else:
            self.f = open(path, "r+b")  # noqa: SIM115
        self.size = max(int(nbytes), 1) if owner else os.path.getsize(path)
        self.mm = mmap.mmap(self.f.fileno(), self.size)
        probe = np.frombuffer(self.mm, np.uint8, count=1)
        self.addr = probe.__array_interface__["data"][0]
        del probe
        if owner:
            _OWNED[self.name] = self
            with _LOCK:
                _DISK["files"] += 1
                _DISK["bytes"] += self.size

    def __buffer__(self, flags):
        return memoryview(self.mm)

    def __release_buffer__(self, view):
        view.release()

    def __del__(self):
        try:
            self.mm.close()
            self.f.close()
        except Exception:  # noqa: BLE001
            pass
        if self.owner:
            with _LOCK:
                _DISK["files"] -= 1
                _DISK["bytes"] -= self.size
            try:
                os.remove(self.path)
            except OSError:  # (removed with the folder at the next start)
                pass


def configure_spill(limit_bytes: float, folder: str | None = None) -> None:
    """Memory limit for this process's large arrays (0: none) and the folder for the rest
    (default: the system's temporary folder). Clears spill folders left by programs that
    ended without cleaning up."""
    base = os.path.join(folder or _tempdir(), "npyviewer-spill")
    _SPILL["limit"] = max(0, int(limit_bytes or 0))
    _SPILL["folder"] = os.path.join(base, str(os.getpid()))
    if _SPILL["limit"]:
        _clean_stale(base)


def _tempdir() -> str:
    import tempfile
    return tempfile.gettempdir()


def _pid_alive(pid: int) -> bool:
    if pid == os.getpid():
        return True
    if os.name == "nt":
        import ctypes
        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(handle)
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _clean_stale(base: str) -> None:
    import shutil
    try:
        names = os.listdir(base)
    except OSError:
        return
    for name in names:
        if name.isdigit() and not _pid_alive(int(name)):
            shutil.rmtree(os.path.join(base, name), ignore_errors=True)


def cleanup() -> None:
    """Before the program ends without Python's own clean-up (os._exit): remove this
    process's shared memory names (POSIX) and its spill folder (what can be removed)."""
    import shutil
    if os.name != "nt":
        for block in list(_OWNED.values()):
            if isinstance(block, _Block):
                try:
                    block.shm.unlink()
                except Exception:  # noqa: BLE001
                    pass
    if _SPILL["folder"]:
        shutil.rmtree(_SPILL["folder"], ignore_errors=True)


def _on_disk(shape, dtype, nbytes):
    """The array in a file of the spill folder, or None (no limit, below it, or it failed)."""
    if not _SPILL["limit"] or nbytes < MIN_BYTES:
        return None
    with _LOCK:
        used = _STATS["bytes"]
    if used + nbytes <= _SPILL["limit"]:
        return None
    try:
        os.makedirs(_SPILL["folder"], exist_ok=True)
        path = os.path.join(_SPILL["folder"], "npv_" + secrets.token_hex(8) + ".bin")
        block = _FileBlock(path, nbytes, owner=True)
    except Exception:  # noqa: BLE001 - e.g. disk full: shared memory then
        return None
    return np.ndarray(shape, dtype, buffer=block)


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
    if _SPILL["limit"]:
        arr = _on_disk(shape, dtype, nbytes)
        if arr is not None:
            return arr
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
    return base if isinstance(base, (_Block, _FileBlock)) else None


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
    if block is None and name.startswith("file:"):  # in the spill folder
        block = cache[name] = _FileBlock(name[5:], 0, owner=False)
    if block is None:
        sm = _shared_memory()
        kw = {"track": False} if sys.version_info >= (3, 13) else {}
        block = cache[name] = _Block(sm.SharedMemory(name=name, **kw), owner=False)
    return np.ndarray(shape, np.dtype(dtype), buffer=block, offset=offset, strides=strides)


def stats() -> dict:
    with _LOCK:
        return {**_STATS, "disk_files": _DISK["files"], "disk_bytes": _DISK["bytes"]}
