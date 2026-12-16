"""Drawing very many lines in helper processes, in parallel (used via drawing.LinesLayer).

Matplotlib holds Python's interpreter lock while it fills pixels, and thousands of
overlapping lines cover millions of pixels - in the window's own process that
freezes it, and threads do not help. So such lines are drawn by a pool of helper
processes: each draws a slice of the lines (in file order) onto a transparent
image of the axes' size, and the images are laid over each other in the same
order - the same picture as drawing them one after another, made on all cores,
while the window stays responsive (and the work can be dropped at any time).

The figure itself stays a normal live matplotlib figure; the lines are shown as
one image in it and drawn again after zooming, panning or resizing.
"""

import os
import threading
import time

import numpy as np

_POOL = None
_POOL_SIZE = 0
_POOL_LOCK = threading.Lock()
_LAST_USE = 0.0
WORKERS = 0       # helper processes (Settings -> Figure processes; 0: 4)
IDLE_SECONDS = 120  # unused that long: the helpers end (each holds matplotlib: a few hundred MB)


def workers() -> int:
    return max(1, min(WORKERS or 4, os.cpu_count() or 1, 64))


def set_workers(n: int) -> None:
    """A new number of helper processes (used from the next figure that needs them)."""
    global WORKERS
    WORKERS = int(n or 0)


def _busy(pool) -> bool:
    return bool(getattr(pool, "_pending_work_items", None))


def _pool():
    """The helper processes - started only now, at the first figure that needs them."""
    global _POOL, _POOL_SIZE, _LAST_USE
    with _POOL_LOCK:
        _LAST_USE = time.monotonic()
        if _POOL is not None and _POOL_SIZE != workers() and not _busy(_POOL):
            _stop_locked()  # (the setting changed)
        if _POOL is None:
            import multiprocessing
            from concurrent.futures import ProcessPoolExecutor
            from .procpool import watch_parent
            _POOL_SIZE = workers()
            _POOL = ProcessPoolExecutor(max_workers=_POOL_SIZE, mp_context=multiprocessing.get_context("spawn"),
                                        initializer=watch_parent)
            threading.Thread(target=_watch_idle, args=(_POOL,), daemon=True, name="rasterize-idle").start()
        return _POOL


def _watch_idle(pool) -> None:
    """End the helpers after a while without work (they start again when needed)."""
    global _LAST_USE
    while True:
        time.sleep(5)
        with _POOL_LOCK:
            if _POOL is not pool:
                return
            if _busy(pool):
                _LAST_USE = time.monotonic()
            elif time.monotonic() - _LAST_USE > IDLE_SECONDS:
                _stop_locked()
                return


def _stop_locked() -> None:
    global _POOL
    procs = list((getattr(_POOL, "_processes", None) or {}).values())
    _POOL.shutdown(wait=False, cancel_futures=True)
    _POOL = None
    from .procpool import stop_workers
    stop_workers(procs, wait=0.3)  # (a busy one would keep the program alive at exit)


def shutdown() -> None:
    with _POOL_LOCK:
        if _POOL is not None:
            _stop_locked()


# --------------------------------------------------------------- the worker
def draw_chunk(task: dict):
    """In a helper process: draw some lines onto a transparent RGBA image."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.collections import LineCollection
    from matplotlib.figure import Figure

    w, h, dpi = task["width"], task["height"], task["dpi"]
    if "shm" in task:
        from multiprocessing import shared_memory
        shm = shared_memory.SharedMemory(name=task["shm"])
        try:
            allsegs = np.ndarray(task["shape"], dtype=np.float64, buffer=shm.buf)
            segs = np.array(allsegs[task["start"]:task["stop"]])
        finally:
            shm.close()
    else:
        segs = task["segments"]
    fig = Figure(figsize=(w / dpi, h / dpi), dpi=dpi)
    fig.patch.set_alpha(0)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_axis_off()
    ax.patch.set_alpha(0)
    ax.set_xlim(*task["xlim"])
    ax.set_ylim(*task["ylim"])
    if task.get("outlines"):  # filled outlines of reduced lines
        from matplotlib.collections import PolyCollection
        coll = PolyCollection(list(segs), facecolors=task["colors"], edgecolors=task["colors"],
                              linewidths=task["lw"], alpha=task["alpha"])
    else:
        coll = LineCollection(segs, colors=task["colors"], linewidths=task["lw"], linestyles=task["ls"],
                              alpha=task["alpha"])
    ax.add_collection(coll)
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    rgba = np.asarray(canvas.buffer_rgba())
    return rgba.shape, rgba.tobytes()


# ---------------------------------------------------------------- requests
class Request:
    """Lines to draw at one size and view; result() once done() - an RGBA array."""

    def __init__(self, segments, colors, lw, ls, alpha, width: int, height: int, dpi: float, xlim, ylim,
                 outlines: bool = False):
        self.cancelled = False
        self._futures, self._shm, self._image, self._error = [], None, None, None
        n = len(segments)
        chunks = max(1, min(workers() * 2, n // 20 or 1))
        bounds = [round(k * n / chunks) for k in range(chunks + 1)]
        colors = np.asarray(colors, dtype=float)
        base = dict(width=width, height=height, dpi=dpi, xlim=tuple(xlim), ylim=tuple(ylim), lw=lw, ls=ls,
                    alpha=alpha, outlines=outlines)
        pool = _pool()
        if isinstance(segments, np.ndarray) and segments.ndim == 3 and segments.nbytes > 4_000_000:
            from multiprocessing import shared_memory
            self._shm = shared_memory.SharedMemory(create=True, size=segments.nbytes)
            np.ndarray(segments.shape, dtype=np.float64, buffer=self._shm.buf)[...] = segments
            for a, b in zip(bounds, bounds[1:]):
                if b > a:
                    self._futures.append(pool.submit(draw_chunk, dict(base, shm=self._shm.name, shape=segments.shape,
                                                                      start=a, stop=b, colors=colors[a:b])))
        else:
            for a, b in zip(bounds, bounds[1:]):
                if b > a:
                    self._futures.append(pool.submit(draw_chunk, dict(base, segments=list(segments[a:b]),
                                                                      colors=colors[a:b])))

    def done(self) -> bool:
        return self.cancelled or all(f.done() for f in self._futures)

    def cancel(self) -> None:
        self.cancelled = True
        for f in self._futures:
            f.cancel()
        self._release()

    def _release(self) -> None:
        if self._shm is not None and all(f.done() for f in self._futures):
            try:
                self._shm.close()
                self._shm.unlink()
            except (FileNotFoundError, OSError):
                pass
            self._shm = None

    def result(self):
        """The composited RGBA image (uint8, rows top to bottom), or raises."""
        if self._image is None:
            out = None
            try:
                for f in self._futures:  # in order: later lines over earlier ones
                    shape, data = f.result()
                    layer = np.frombuffer(data, dtype=np.uint8).reshape(shape).astype(np.float32) / 255.0
                    out = layer if out is None else over(layer, out)
            finally:
                self._release()
            self._image = (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)
        return self._image


def over(top, bottom):
    """Alpha-composite RGBA images (straight alpha, values 0..1): top over bottom."""
    at, ab = top[..., 3:4], bottom[..., 3:4]
    a = at + ab * (1 - at)
    with np.errstate(invalid="ignore", divide="ignore"):
        rgb = np.where(a > 0, (top[..., :3] * at + bottom[..., :3] * ab * (1 - at)) / a, 0)
    return np.concatenate([rgb, a], axis=-1)


# ------------------------------------------------------------- heatmaps
def draw_mesh(task: dict):
    """In a helper process: draw (a vertical strip of) a heatmap onto an RGBA image of the
    axes' size - only the part in view, reduced to about the image's resolution."""
    import warnings
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from . import heatmap_core, shm

    cache: dict = {}
    try:
        Z = shm.attach(task["Z"], cache)
        X = shm.attach(task["X"], cache) if isinstance(task["X"], tuple) else task["X"]
        Y = shm.attach(task["Y"], cache) if isinstance(task["Y"], tuple) else task["Y"]
        w, h, dpi = task["width"], task["height"], task["dpi"]
        (x0, x1), (y0, y1) = task["xlim"], task["ylim"]
        fig = Figure(figsize=(w / dpi, h / dpi), dpi=dpi)
        fig.patch.set_alpha(0)
        ax = fig.add_axes((0, 0, 1, 1))
        ax.set_axis_off()
        ax.patch.set_alpha(0)
        if task.get("logy"):
            ax.set_yscale("log")
        if task.get("logx"):
            ax.set_xscale("log")
        lo_x, hi_x = min(x0, x1), max(x0, x1)
        lo_y, hi_y = min(y0, y1), max(y0, y1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            if np.ndim(X) == 1 and np.ndim(Y) == 1:
                X = np.asarray(X, dtype=float)
                Y = np.asarray(Y, dtype=float)
                cols = _visible(X, lo_x, hi_x)
                order = np.argsort(Y, kind="stable")
                Ys = Y[order]
                keep = order[_visible(Ys, lo_y, hi_y)]
                if keep.size and cols.size:
                    Zv = np.asarray(Z[keep][:, cols], dtype=float)
                    Xv, Yv = X[cols], Y[keep]
                    fc = max(1, Zv.shape[1] // max(2 * w, 1))
                    fr = max(1, Zv.shape[0] // max(2 * h, 1))
                    if fc > 1:
                        c = (Zv.shape[1] // fc) * fc
                        Zv = np.nanmean(Zv[:, :c].reshape(Zv.shape[0], -1, fc), axis=2)
                        Xv = Xv[:c].reshape(-1, fc).mean(axis=1)
                    if fr > 1:
                        r = (Zv.shape[0] // fr) * fr
                        Zv = np.nanmean(Zv[:r].reshape(-1, fr, Zv.shape[1]), axis=1)
                        Yv = Yv[:r].reshape(-1, fr).mean(axis=1)
                    heatmap_core.heatmap(ax, [Xv] * len(Zv), list(Zv), Yv, equal_height=task.get("equal", False),
                                         log=task.get("logy", False), duplicates=task.get("duplicates", "split"),
                                         cmap=task["cmap"], norm=task["norm"])
            else:
                Zf = np.asarray(Z)
                Xb = np.broadcast_to(np.asarray(X, dtype=float), Zf.shape) if np.ndim(X) == 1 else np.asarray(X)
                Yb = (np.broadcast_to(np.asarray(Y, dtype=float)[:, None], Zf.shape) if np.ndim(Y) == 1
                      else np.asarray(Y))
                inside = (Xb >= lo_x) & (Xb <= hi_x) & (Yb >= lo_y) & (Yb <= hi_y)
                rows = np.flatnonzero(inside.any(axis=1))
                cols = np.flatnonzero(inside.any(axis=0))
                if rows.size and cols.size:
                    r0, r1 = max(rows[0] - 1, 0), min(rows[-1] + 2, Zf.shape[0])
                    c0, c1 = max(cols[0] - 1, 0), min(cols[-1] + 2, Zf.shape[1])
                    Zv, Xv, Yv = Zf[r0:r1, c0:c1], Xb[r0:r1, c0:c1], Yb[r0:r1, c0:c1]
                    from .render import _reduce_mesh
                    Zv, Xv, Yv = _reduce_mesh(np.asarray(Zv, dtype=float), np.asarray(Xv, dtype=float),
                                              np.asarray(Yv, dtype=float), max_rows=max(2 * h, 2), max_cols=max(2 * w, 2))
                    if Zv.shape[0] > 1 and Zv.shape[1] > 1:
                        ax.pcolormesh(Xv, Yv, Zv, shading="nearest", cmap=task["cmap"], norm=task["norm"])
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        canvas = FigureCanvasAgg(fig)
        canvas.draw()
        rgba = np.asarray(canvas.buffer_rgba())
        return rgba.shape, rgba.tobytes()
    finally:
        cache.clear()


def _visible(v, lo, hi):
    """Indices of the (sorted or not) positions v within [lo, hi], plus one neighbour on each side."""
    idx = np.flatnonzero((v >= lo) & (v <= hi))
    if idx.size == 0:
        near = np.argsort(np.abs(v - (lo + hi) / 2))[:2]
        return np.sort(near)
    a, b = idx[0], idx[-1]
    return np.arange(max(a - 1, 0), min(b + 2, len(v)))


class MeshRequest:
    """A heatmap to draw at one size and view, in vertical strips on several cores."""

    def __init__(self, Z_desc, X, Y, cmap, norm, width: int, height: int, dpi: float, xlim, ylim, **opts):
        self.cancelled = False
        self._image = None
        strips = max(1, min(workers(), width // 240))
        bounds = [round(k * width / strips) for k in range(strips + 1)]
        x0, x1 = xlim
        logx = opts.get("logx", False)
        pool = _pool()
        self._futures = []
        for a, b in zip(bounds, bounds[1:]):
            if b <= a:
                continue
            if logx and x0 > 0 and x1 > 0:
                lx0, lx1 = np.log10(x0), np.log10(x1)
                sub = (10 ** (lx0 + (lx1 - lx0) * a / width), 10 ** (lx0 + (lx1 - lx0) * b / width))
            else:
                sub = (x0 + (x1 - x0) * a / width, x0 + (x1 - x0) * b / width)
            task = dict(Z=Z_desc, X=X, Y=Y, cmap=cmap, norm=norm, width=b - a, height=height, dpi=dpi,
                        xlim=sub, ylim=tuple(ylim), **opts)
            self._futures.append(pool.submit(draw_mesh, task))

    def done(self) -> bool:
        return self.cancelled or all(f.done() for f in self._futures)

    def cancel(self) -> None:
        self.cancelled = True
        for f in self._futures:
            f.cancel()

    def result(self):
        if self._image is None:
            parts = []
            for f in self._futures:
                shape, data = f.result()
                parts.append(np.frombuffer(data, dtype=np.uint8).reshape(shape))
            self._image = np.ascontiguousarray(np.hstack(parts))
        return self._image
