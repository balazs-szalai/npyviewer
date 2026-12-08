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

import numpy as np

_POOL = None
_POOL_LOCK = threading.Lock()


def workers() -> int:
    return max(1, min(os.cpu_count() or 1, 16))


def _pool():
    global _POOL
    with _POOL_LOCK:
        if _POOL is None:
            import multiprocessing
            from concurrent.futures import ProcessPoolExecutor
            _POOL = ProcessPoolExecutor(max_workers=workers(), mp_context=multiprocessing.get_context("spawn"))
        return _POOL


def shutdown() -> None:
    global _POOL
    with _POOL_LOCK:
        if _POOL is not None:
            _POOL.shutdown(wait=False, cancel_futures=True)
            _POOL = None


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
