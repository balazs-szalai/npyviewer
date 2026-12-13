"""Fast drawing of long lines and of many lines (used by render.py).

* Long lines are drawn reduced to the minimum and maximum of each of ~2000 bins
  along x: on screen that looks exactly like the full line (a pixel column shows
  the range of the points in it), but drawing is far faster. When you zoom or
  pan, the visible part is reduced again from the full data, so detail appears
  as you zoom in.
* Many lines of one variable (one per file) become one LineCollection - one
  artist instead of thousands.

Only lines without markers whose x increases (or decreases) are reduced;
everything else is drawn as it is.
"""

import warnings

import numpy as np
from matplotlib.collections import LineCollection

BINS = 2000           # bins across the visible x range (>= the width of a screen in pixels)
MIN_POINTS = 2 * BINS  # shorter lines are drawn as they are


def _monotonic_x(x) -> np.ndarray | None:
    """x as float, increasing - or None if it cannot be reduced (unsorted, dates...)."""
    x = np.asarray(x)
    if x.ndim != 1 or x.dtype.kind not in "iuf" or x.size < 2:
        return None
    d = np.diff(x)
    if np.all(d >= 0):
        return x
    return None


def _range(x, lo, hi):
    n = len(x)
    if lo is None:
        return 0, n
    if lo > hi:
        lo, hi = hi, lo
    i0 = max(0, int(np.searchsorted(x, lo, "left")) - 1)
    i1 = min(n, int(np.searchsorted(x, hi, "right")) + 1)
    return i0, i1


def reduce_rows(x, Y, lo=None, hi=None, bins: int = BINS):
    """Min/max reduction of rows sharing one increasing x: (xr, Yr) with Yr of shape
    (rows, points). Rows with few points in the range are returned as they are."""
    Y = np.asarray(Y)
    one = Y.ndim == 1
    if one:
        Y = Y[None, :]
    i0, i1 = _range(x, lo, hi)
    m = i1 - i0
    if m <= 2 * bins:
        xr, Yr = x[i0:i1], Y[:, i0:i1]
        return xr, (Yr[0] if one else Yr)
    k = -(-m // bins)
    nb = -(-m // k)
    seg = Y[:, i0:i1]
    if seg.dtype.kind != "f":
        seg = seg.astype(float)
    pad = nb * k - m
    if pad:
        seg = np.concatenate([seg, np.full((seg.shape[0], pad), np.nan)], axis=1)
    blocks = seg.reshape(seg.shape[0], nb, k)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # bins that are all NaN stay gaps
        low = np.nanmin(blocks, axis=2)
        high = np.nanmax(blocks, axis=2)
    xs = x[i0:i1]
    starts = xs[::k][:nb]
    ends = xs[np.minimum(np.arange(1, nb + 1) * k, m) - 1]
    xr = np.empty(2 * nb, dtype=float)
    xr[0::2], xr[1::2] = starts, ends
    Yr = np.empty((seg.shape[0], 2 * nb), dtype=float)
    Yr[:, 0::2], Yr[:, 1::2] = low, high
    return xr, (Yr[0] if one else Yr)


def envelope(xr, Yr):
    """Outlines (polygons) of reduced rows: per bin from the lowest to the highest value.
    Filling an outline once is much faster than stroking the dense zigzag, and looks the
    same. xr, Yr as returned by reduce_rows (pairs per bin). Returns (rows, 2*bins, 2)."""
    Yr = np.atleast_2d(Yr)
    xc = (xr[0::2] + xr[1::2]) / 2
    low, high = Yr[:, 0::2], Yr[:, 1::2]
    verts = np.empty((Yr.shape[0], 2 * xc.size, 2))
    verts[:, :, 0] = np.concatenate([xc, xc[::-1]])
    verts[:, :, 1] = np.concatenate([high, low[:, ::-1]], axis=1)
    return verts


def _has_markers(kw) -> bool:
    m = kw.get("marker")
    return m not in (None, "", "None", "none")


# ------------------------------------------------------------------- one line
def add_line(ax, x, y, **kw):
    """ax.plot(x, y, **kw) - for a long line, its outline per pixel column (re-made on zoom)."""
    xm = _monotonic_x(x) if len(y) > MIN_POINTS and not _has_markers(kw) else None
    y = np.asarray(y)
    if xm is None or y.dtype.kind not in "iuf":
        return ax.plot(x, y, **kw)[0]
    from matplotlib.collections import PolyCollection
    line = ax.plot([], [], **kw)[0]  # style, legend entry; shows the real points when zoomed in
    color = line.get_color()
    poly = PolyCollection([], facecolors=color, edgecolors=color, linewidths=line.get_linewidth(),
                          alpha=kw.get("alpha"))
    ax.add_collection(poly, autolim=False)
    line._npyviewer_full = (xm, y)
    line._npyviewer_poly = poly
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lims = [[float(xm[0]), float(np.nanmin(y))], [float(xm[-1]), float(np.nanmax(y))]]
    if np.isfinite(lims).all():
        ax.update_datalim(lims)
    _show_line(line)
    _watch(ax)
    return line


def _show_line(line, lo=None, hi=None) -> None:
    xm, y = line._npyviewer_full
    i0, i1 = _range(xm, lo, hi)
    poly = line._npyviewer_poly
    if i1 - i0 <= 2 * BINS:  # zoomed in: the real points
        line.set_data(xm[i0:i1], y[i0:i1])
        poly.set_visible(False)
    else:
        xr, yr = reduce_rows(xm, y, lo, hi)
        line.set_data([], [])
        poly.set_verts(list(envelope(xr, yr)))
        poly.set_visible(True)


# ------------------------------------------------------------- many lines
def add_rows(ax, xs, ys, colors, layer: bool = False, **kw):
    """One LineCollection for many lines (one per file). xs/ys: per-file arrays.
    layer=True: if there are very many points (and linear axes), a LinesLayer drawn
    by helper processes instead. Returns the artist, or None if these lines cannot
    be combined."""
    if _has_markers(kw) or not ys:
        return None
    if layer and ax.get_xscale() == "linear" and ax.get_yscale() == "linear":
        total = sum(min(np.size(y), 2 * BINS) for y in ys)
        if total >= LAYER_POINTS:
            x0 = xs[0]
            same_x = all(x is x0 for x in xs) or (
                all(np.shape(x) == np.shape(x0) for x in xs) and all(np.array_equal(x, x0) for x in xs[1:]))
            xm = _monotonic_x(x0) if same_x else None
            lw = kw.get("lw", kw.get("linewidth"))
            ls = kw.get("ls", kw.get("linestyle", "-"))
            if xm is not None and all(np.shape(y) == np.shape(xm) for y in ys):
                from .heatmap_core import stack_rows
                rows = stack_rows(ys)
                if rows.dtype.kind in "iuf":
                    return LinesLayer(ax, xm, rows, None, colors, lw, ls, kw.get("alpha"))
            return LinesLayer(ax, None, None, list(zip(xs, ys)), colors, lw, ls, kw.get("alpha"))
    lw = kw.get("lw", kw.get("linewidth"))
    ls = kw.get("ls", kw.get("linestyle", "-"))
    alpha = kw.get("alpha")
    x0 = xs[0]
    same_x = all(x is x0 for x in xs) or (
        all(np.shape(x) == np.shape(x0) for x in xs) and all(np.array_equal(x, x0) for x in xs[1:]))
    xm = _monotonic_x(x0) if same_x else None
    rows = None
    if xm is not None and all(np.shape(y) == np.shape(xm) for y in ys):
        from .heatmap_core import stack_rows
        rows = stack_rows(ys)
        if rows.dtype.kind not in "iuf":
            rows = None
    if rows is not None and rows.shape[1] > MIN_POINTS:  # long: outlines, re-made on zoom
        from matplotlib.collections import PolyCollection
        xr, Yr = reduce_rows(xm, rows)
        pc = PolyCollection(list(envelope(xr, Yr)), facecolors=list(colors), edgecolors=list(colors),
                            linewidths=lw, alpha=alpha)
        ax.add_collection(pc)
        ax.autoscale_view()
        pc._npyviewer_full = (xm, rows)
        _watch(ax)
        return pc
    if rows is not None:
        segments = np.empty(rows.shape + (2,))
        segments[..., 0], segments[..., 1] = xm, rows
    else:
        segments = []
        for x, y in zip(xs, ys):
            xmi = _monotonic_x(x)
            y = np.asarray(y, dtype=float)
            if xmi is not None and len(y) > MIN_POINTS:
                x, y = reduce_rows(xmi, y)
            segments.append(np.column_stack([np.asarray(x, dtype=float), y]))
    lc = LineCollection(segments, colors=list(colors), linewidths=lw, linestyles=ls, alpha=alpha)
    ax.add_collection(lc)
    ax.autoscale_view()
    return lc


# ----------------------------------------------------------- zoom and pan
def _watch(ax) -> None:
    if getattr(ax, "_npyviewer_watched", False):
        return
    ax._npyviewer_watched = True
    ax.callbacks.connect("xlim_changed", _rezoom)


def _rezoom(ax) -> None:
    lo, hi = ax.get_xlim()
    for line in ax.lines:
        if getattr(line, "_npyviewer_full", None) is not None:
            _show_line(line, lo, hi)
    for coll in ax.collections:
        full = getattr(coll, "_npyviewer_full", None)
        if full is not None:  # outlines of many rows
            coll.set_verts(list(_row_outlines(full[0], full[1], lo, hi)))


def _row_outlines(xm, rows, lo=None, hi=None):
    """Outlines per row for the visible range: the min..max envelope when the rows are
    long there, else the rows themselves (traced there and back - looks like the line)."""
    i0, i1 = _range(xm, lo, hi)
    if i1 - i0 > 2 * BINS:
        return envelope(*reduce_rows(xm, rows, lo, hi))
    verts = np.empty((rows.shape[0], i1 - i0, 2))
    verts[..., 0], verts[..., 1] = xm[i0:i1], rows[:, i0:i1]
    return np.concatenate([verts, verts[:, ::-1]], axis=1)


# ------------------------------------------- very many lines: helper processes
LAYER_POINTS = 1_000_000  # from this many points (after reduction) lines are drawn by helper processes


class LinesLayer:
    """Many lines shown as one image that helper processes draw (rasterize.py).

    The image is made for the axes' current size and view; after zooming, panning
    or resizing the figure view asks for a new one (until then the old one is shown).
    """

    what = "lines"

    def __init__(self, ax, xm, rows, ragged, colors, lw=None, ls="-", alpha=None):
        from matplotlib.colors import to_rgba_array
        from matplotlib.image import AxesImage

        self.ax, self.xm, self.rows, self.ragged = ax, xm, rows, ragged
        self.colors = to_rgba_array(list(colors))
        self.lw = lw if lw is not None else 1.5
        self.ls, self.alpha = ls, alpha
        self.target = self.pending_target = None
        self.request = None
        self._token = None
        self.failed = False
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            if rows is not None:
                x0, x1 = float(xm[0]), float(xm[-1])
                y0, y1 = float(np.nanmin(rows)), float(np.nanmax(rows))
            else:
                x0 = min(float(np.nanmin(x)) for x, _ in ragged)
                x1 = max(float(np.nanmax(x)) for x, _ in ragged)
                y0 = min(float(np.nanmin(y)) for _, y in ragged)
                y1 = max(float(np.nanmax(y)) for _, y in ragged)
        if np.isfinite([x0, x1, y0, y1]).all():
            ax.update_datalim([[x0, y0], [x1, y1]])
        ax.autoscale_view()
        self.image = AxesImage(ax, interpolation="nearest", origin="upper", zorder=2)
        self.image.set_data(np.zeros((1, 1, 4), dtype=np.uint8))
        self.image._extent = (x0, x1, y0, y1)
        self.image.set_visible(False)
        ax.add_image(self.image)
        layers = getattr(ax, "_npyviewer_layers", None)
        if layers is None:
            layers = ax._npyviewer_layers = []
        layers.append(self)

    @property
    def count(self) -> int:
        return self.rows.shape[0] if self.rows is not None else len(self.ragged)

    def wanted(self):
        """(width, height, dpi, xlim, ylim) the image should have now."""
        bbox = self.ax.get_window_extent()
        return (max(1, int(round(bbox.width))), max(1, int(round(bbox.height))),
                float(self.ax.figure.dpi), tuple(self.ax.get_xlim()), tuple(self.ax.get_ylim()))

    def _segments(self, width: int, xlim):
        bins = max(200, width)
        lo, hi = xlim
        if self.rows is not None:
            i0, i1 = _range(self.xm, lo, hi)
            if i1 - i0 > 2 * bins:  # reduced: outlines (filled once - much faster than strokes)
                xr, Yr = reduce_rows(self.xm, self.rows, lo, hi, bins)
                return envelope(xr, Yr), True
            segs = np.empty((self.rows.shape[0], i1 - i0, 2))
            segs[..., 0], segs[..., 1] = self.xm[i0:i1], self.rows[:, i0:i1]
            return segs, False
        out = []
        for x, y in self.ragged:
            xm = _monotonic_x(x)
            if xm is not None and len(y) > 2 * bins:
                x, y = reduce_rows(xm, np.asarray(y, dtype=float), lo, hi, bins)
            out.append(np.column_stack([np.asarray(x, dtype=float), np.asarray(y, dtype=float)]))
        return out, False

    def start(self, target) -> None:
        """Ask the helper processes for an image (preparing the data in a background thread)."""
        import threading
        from . import rasterize
        self.cancel()
        w, h, dpi, xlim, ylim = target
        self.pending_target = target
        token = self._token = object()

        def prepare():
            try:
                segs, outlines = self._segments(w, xlim)
                request = rasterize.Request(segs, self.colors, self.lw, self.ls, self.alpha,
                                            w, h, dpi, xlim, ylim, outlines=outlines)
            except Exception as e:  # noqa: BLE001 - reported by poll()
                request = _Failed(e)
            if token is self._token:
                self.request = request
            elif not isinstance(request, _Failed):
                request.cancel()

        self.request = _Preparing()
        threading.Thread(target=prepare, daemon=True, name="npyviewer-lines").start()

    def cancel(self) -> None:
        self._token = None
        if self.request is not None:
            self.request.cancel()
        self.request, self.pending_target = None, None

    def poll(self) -> bool:
        """True when a new image arrived (the canvas should be redrawn)."""
        req = self.request
        if req is None or not req.done():
            return False
        self.request = None
        if req.cancelled:
            return False
        try:
            image = req.result()
        except Exception:  # noqa: BLE001 - e.g. the helper processes could not start: draw directly
            self.failed = True
            self._draw_directly()
            return True
        _w, _h, _dpi, xlim, ylim = self.pending_target
        self.image.set_data(image)
        self.image._extent = (xlim[0], xlim[1], ylim[0], ylim[1])
        self.image.set_visible(True)
        self.image.stale = True
        self.target, self.pending_target = self.pending_target, None
        return True

    def _draw_directly(self) -> None:
        self.image.remove()
        self.ax._npyviewer_layers.remove(self)
        if self.rows is not None:
            add_rows(self.ax, [self.xm] * self.count, list(self.rows), self.colors, lw=self.lw, ls=self.ls,
                     alpha=self.alpha)
        else:
            add_rows(self.ax, [x for x, _ in self.ragged], [y for _, y in self.ragged], self.colors,
                     lw=self.lw, ls=self.ls, alpha=self.alpha)


class MeshLayer:
    """A large heatmap shown as an image that the helper processes draw (rasterize.py),
    in strips on several cores and only at the axes' resolution: with dozens of big
    heatmaps the figure is drawn on all cores instead of one, and zooming / panning
    re-draws just this image (until then the old one is shown, stretched)."""

    what = "heatmaps"

    def __init__(self, ax, Z, X, Y, cmap, norm, equal=False, logy=False, logx=False, duplicates="split"):
        from matplotlib.image import AxesImage
        from . import shm
        self.ax = ax
        Z = np.asarray(Z, dtype=float)
        self.Z = Z if shm.describe(Z) is not None else _shared_copy(Z)
        self.X = X if np.ndim(X) == 1 else (X if shm.describe(np.asarray(X)) is not None else _shared_copy(X))
        self.Y = Y if np.ndim(Y) == 1 else (Y if shm.describe(np.asarray(Y)) is not None else _shared_copy(Y))
        self.cmap, self.norm = cmap, norm
        self.opts = dict(equal=equal, logy=logy, logx=logx, duplicates=duplicates)
        self.target = self.pending_target = None
        self.request = None
        self.failed = False
        x0, x1, y0, y1 = _mesh_extent(X, Y, Z.shape, logy)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        self.image = AxesImage(ax, interpolation="nearest", origin="upper", zorder=1)
        self.image.set_data(np.zeros((1, 1, 4), dtype=np.uint8))
        self.image._extent = (x0, x1, y0, y1)
        self.image.set_visible(False)
        ax.add_image(self.image)
        layers = getattr(ax, "_npyviewer_layers", None)
        if layers is None:
            layers = ax._npyviewer_layers = []
        layers.append(self)

    count = 1

    def wanted(self):
        bbox = self.ax.get_window_extent()
        return (max(1, int(round(bbox.width))), max(1, int(round(bbox.height))),
                float(self.ax.figure.dpi), tuple(self.ax.get_xlim()), tuple(self.ax.get_ylim()))

    def start(self, target) -> None:
        from . import rasterize, shm
        self.cancel()
        w, h, dpi, xlim, ylim = target
        self.pending_target = target
        desc = shm.describe

        def ref(a):
            return desc(np.asarray(a)) if np.ndim(a) == 2 else np.asarray(a, dtype=float)
        try:
            self.request = rasterize.MeshRequest(desc(self.Z), ref(self.X), ref(self.Y), self.cmap, self.norm,
                                                 w, h, dpi, xlim, ylim, **self.opts)
        except Exception as e:  # noqa: BLE001 - poll() falls back to drawing it here
            self.request = _Failed(e)

    def cancel(self) -> None:
        if self.request is not None:
            self.request.cancel()
        self.request, self.pending_target = None, None

    def poll(self) -> bool:
        req = self.request
        if req is None or not req.done():
            return False
        self.request = None
        if req.cancelled:
            return False
        try:
            image = req.result()
        except Exception:  # noqa: BLE001
            self.failed = True
            self._draw_directly()
            return True
        _w, _h, _dpi, xlim, ylim = self.pending_target
        self.image.set_data(image)
        self.image._extent = (xlim[0], xlim[1], ylim[0], ylim[1])
        self.image.set_visible(True)
        self.image.stale = True
        self.target, self.pending_target = self.pending_target, None
        return True

    def _draw_directly(self) -> None:
        from . import heatmap_core
        self.image.remove()
        self.ax._npyviewer_layers.remove(self)
        Z, X, Y = np.asarray(self.Z), self.X, self.Y
        if np.ndim(X) == 1 and np.ndim(Y) == 1:
            heatmap_core.heatmap(self.ax, [np.asarray(X)] * len(Z), list(Z), np.asarray(Y), equal_height=self.opts["equal"],
                                 log=self.opts["logy"], duplicates=self.opts["duplicates"], cmap=self.cmap, norm=self.norm)
        else:
            Xb = np.broadcast_to(X, Z.shape) if np.ndim(X) == 1 else np.asarray(X)
            Yb = np.broadcast_to(np.asarray(Y)[:, None], Z.shape) if np.ndim(Y) == 1 else np.asarray(Y)
            self.ax.pcolormesh(Xb, Yb, Z, shading="nearest", cmap=self.cmap, norm=self.norm, rasterized=True)


def _shared_copy(a):
    from . import shm
    a = np.asarray(a, dtype=float)
    out = shm.empty(a.shape, a.dtype, force=True)
    out[...] = a
    return out


def _mesh_extent(X, Y, shape, logy):
    """Data limits of a heatmap: the outer cell edges."""
    from . import heatmap_core
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if np.ndim(X) == 1:
            ex = heatmap_core.edges(np.unique(np.asarray(X, dtype=float)))
            x0, x1 = float(ex[0]), float(ex[-1])
        else:
            x0, x1 = float(np.nanmin(X)), float(np.nanmax(X))
        if np.ndim(Y) == 1:
            u = np.unique(np.asarray(Y, dtype=float))
            ey = heatmap_core.edges(np.log10(u)) if logy and np.all(u > 0) else heatmap_core.edges(u)
            y0, y1 = float(ey[0]), float(ey[-1])
            if logy and np.all(u > 0):
                y0, y1 = 10 ** y0, 10 ** y1
        else:
            y0, y1 = float(np.nanmin(Y)), float(np.nanmax(Y))
    if not x1 > x0:
        x0, x1 = x0 - 0.5, x0 + 0.5
    if not y1 > y0:
        y0, y1 = y0 - 0.5, y0 + 0.5
    return x0, x1, y0, y1


class _Preparing:
    """Placeholder while the data for the helper processes is being prepared."""
    cancelled = False

    def done(self) -> bool:
        return False

    def cancel(self) -> None:
        self.cancelled = True


class _Failed:
    def __init__(self, error):
        self.error, self.cancelled = error, False

    def done(self) -> bool:
        return True

    def cancel(self) -> None:
        pass

    def result(self):
        raise self.error


def layers_of(fig) -> list:
    return [layer for ax in fig.axes for layer in getattr(ax, "_npyviewer_layers", [])]
