"""Heatmap drawing and aggregation over files, shared by the viewer and by
exported scripts.

The functions below are copied verbatim into exported scripts, so they only
use numpy, warnings and a matplotlib Axes - keep it that way.
"""

import warnings

import numpy as np


def edges(c):
    """Cell edges around centre values."""
    c = np.asarray(c, dtype=float)
    if c.size == 1:
        return np.array([c[0] - 0.5, c[0] + 0.5])
    mid = (c[1:] + c[:-1]) / 2
    return np.concatenate([[2 * c[0] - mid[0]], mid, [2 * c[-1] - mid[-1]]])


def resample(x0, x, row):
    """row (given at x) on the grid x0; NaN where x0 is outside the range of x."""
    x0 = np.asarray(x0, dtype=float)
    x, row = np.asarray(x, dtype=float), np.asarray(row, dtype=float)
    if x is x0 or _same_grid(x0, x):
        return row
    if not np.all(np.diff(x) > 0):  # np.interp needs increasing x; sort only if necessary
        o = np.argsort(x)
        x, row = x[o], row[o]
    return np.interp(x0, x, row, left=np.nan, right=np.nan)


def _steps(xs):
    """Typical point spacing of each file (median of its x differences)."""
    out = []
    for x in xs:
        x = np.asarray(x, dtype=float)
        x = x[np.isfinite(x)]
        d = np.diff(x)
        if not (np.all(d > 0) or np.all(d < 0)):  # sorting only if x is not monotonic
            d = np.diff(np.sort(x))
        d = np.abs(d[d != 0])
        if d.size:
            out.append(float(np.median(d)))
    return out


def common_grid(xs, how="union", max_points=200_000):
    """Evenly spaced x covering all files ("union") or only where all have data
    ("overlap"), as finely spaced as the finest file."""
    finite = [np.asarray(x, dtype=float) for x in xs]
    finite = [x[np.isfinite(x)] for x in finite]
    lows, highs = [x.min() for x in finite], [x.max() for x in finite]
    a, b = (min(lows), max(highs)) if how == "union" else (max(lows), min(highs))
    if not b > a:
        raise ValueError("the x ranges of the files do not overlap")
    steps = _steps(finite)
    step = min(steps) if steps else (b - a) / 100
    n = int(min(max_points, np.ceil((b - a) / step - 1e-9) + 1))  # never coarser than step
    return np.linspace(a, b, max(n, 2))


def bin_rows(xs, rows, how="mean"):
    """All points of all files, averaged in x bins about one point spacing wide.

    Returns (x, y, band_low, band_high) like aggregate(); x is the mean x of the
    points in each bin, empty bins are left out.
    """
    allx = np.concatenate([np.asarray(x, dtype=float).ravel() for x in xs])
    ally = np.concatenate([np.asarray(r, dtype=float).ravel() for r in rows])
    ok = np.isfinite(allx) & np.isfinite(ally)
    allx, ally = allx[ok], ally[ok]
    if allx.size == 0:
        raise ValueError("no finite data")
    steps = _steps(xs)
    width = max(steps) if steps else 1.0
    # bin edges a quarter bin before the first point: points of a regular grid (and
    # of a grid shifted by half a step) then lie well inside a bin, never on an edge
    a = allx.min() - width / 4
    nbins = int(min(200_000, np.floor((allx.max() - a) / width) + 1))
    idx = np.clip(np.floor((allx - a) / width + 1e-9).astype(int), 0, nbins - 1)
    count = np.bincount(idx, minlength=nbins)
    keep = count > 0
    xmean = np.bincount(idx, allx, nbins)[keep] / count[keep]
    total = np.bincount(idx, ally, nbins)
    mean = total[keep] / count[keep]
    low = high = None
    if how == "sum":
        y = total[keep]
    elif how == "median":
        order = np.lexsort((ally, idx))
        bounds = np.cumsum(count)[keep]
        starts = bounds - count[keep]
        ys = ally[order]
        y = np.array([np.median(ys[s:e]) for s, e in zip(starts, bounds)])
    else:
        y = mean
        if how == "mean_std":
            var = np.bincount(idx, ally ** 2, nbins)[keep] / count[keep] - mean ** 2
            s = np.sqrt(np.clip(var, 0, None))
            low, high = mean - s, mean + s
        elif how == "minmax":
            lo = np.full(nbins, np.inf)
            hi = np.full(nbins, -np.inf)
            np.minimum.at(lo, idx, ally)
            np.maximum.at(hi, idx, ally)
            low, high = lo[keep], hi[keep]
    return xmean, y, low, high


def _same_grid(a, b) -> bool:
    """Same x values (cheap checks first; tolerance only as a fallback)."""
    if a is b:
        return True
    if a.shape != b.shape:
        return False
    if a.size == 0 or np.array_equal(a, b):
        return True

    def close(p, q):  # np.isclose for two numbers, without its overhead
        return p == q or (p != p and q != q) or abs(p - q) <= 1e-8 + 1e-5 * abs(q)

    if not (close(float(a[0]), float(b[0])) and close(float(a[-1]), float(b[-1]))):
        return False
    return bool(np.array_equal(a, b, equal_nan=True) or np.allclose(a, b, equal_nan=True))


def group_by_grid(xs):
    """Indices of the files grouped by identical x values: [[0, 2], [1], ...]."""
    groups, by_shape = [], {}
    for i, x in enumerate(xs):
        x = np.asarray(x, dtype=float)
        candidates = by_shape.setdefault(x.shape, [])
        for ref, idx in candidates:
            if ref is x or _same_grid(ref, x):
                idx.append(i)
                break
        else:
            group = (x, [i])
            candidates.append(group)
            groups.append(group)
    return [idx for _, idx in groups]


def combine_rows(xs, rows, how="mean"):
    """Combine rows into one, on the x grid of the first (others are interpolated)."""
    stack = [resample(xs[0], x, r) for x, r in zip(xs, rows)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # columns that are all NaN
        return np.nanmedian(stack, axis=0) if how == "median" else np.nanmean(stack, axis=0)


def rows_view(rows):
    """The rows as one array with an extra first axis if they are consecutive rows
    of one array (as after loading many same-shaped files) - else None."""
    first = rows[0]
    base = getattr(first, "base", None)
    if not (isinstance(first, np.ndarray) and isinstance(base, np.ndarray)
            and base.ndim == first.ndim + 1 and base.flags.c_contiguous and base.dtype == first.dtype
            and base.shape[1:] == first.shape and base.strides[1:] == first.strides):
        return None
    for r in rows:
        if not (isinstance(r, np.ndarray) and r.base is base and r.shape == first.shape and r.dtype == first.dtype):
            return None
    step = base.strides[0]
    address = first.__array_interface__["data"][0]
    offset = address - base.__array_interface__["data"][0]
    if step <= 0 or offset % step:
        return None
    start = offset // step
    end = start + len(rows)
    if end > base.shape[0]:
        return None
    for k, r in enumerate(rows):
        if r.__array_interface__["data"][0] != address + k * step:
            return None
    return base[start:end]


# Row views handed out for stacked arrays (after loading, by batched expressions):
# id(base) -> (weakref to base, weakrefs to the row views, {id(view): row}).
# Lets known_rows_view() recognise consecutive rows by identity instead of
# checking the memory address of every row.
_KNOWN_ROWS: dict = {}


def register_rows(base, rows) -> None:
    import weakref

    key = id(base)
    try:
        ref = weakref.ref(base, lambda _r, key=key: _KNOWN_ROWS.pop(key, None))
        _KNOWN_ROWS[key] = (ref, [weakref.ref(r) for r in rows], {id(r): k for k, r in enumerate(rows)})
    except TypeError:
        pass


def known_rows_view(rows):
    """rows_view(), fast for rows that were registered with register_rows()."""
    first = rows[0]
    base = getattr(first, "base", None)
    entry = _KNOWN_ROWS.get(id(base)) if base is not None else None
    if entry is not None and entry[0]() is base:
        start = entry[2].get(id(first))
        if start is not None:
            refs = entry[1][start:start + len(rows)]
            if len(refs) == len(rows) and all(w() is r for w, r in zip(refs, rows)):
                return base[start:start + len(rows)]
    return rows_view(rows)


def stack_rows(rows):
    """Rows as one array with an extra first axis - without copying if possible."""
    view = rows_view(rows)
    if view is not None:
        return view
    first = np.asarray(rows[0])
    if first.dtype.kind in "biufc" and len(rows) * first.nbytes >= (1 << 20):
        try:  # large: in shared memory, so helper processes (drawing, computing) read it in place
            from . import shm
            out = shm.empty((len(rows),) + first.shape, first.dtype)
            for k, r in enumerate(rows):
                out[k] = r
            return out
        except ImportError:  # (copied into an exported script: no npyviewer there)
            pass
    return np.stack(rows)


def _block_stats(block):
    """accumulate() statistics of a 2-D block of rows (one row per file)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        if not np.isnan(block).any():
            n = block.shape[0]
            mean = block.mean(axis=0)
            return (np.full(block.shape[1], float(n)), mean, ((block - mean) ** 2).sum(axis=0),
                    block.sum(axis=0), block.min(axis=0), block.max(axis=0))
        ok = ~np.isnan(block)
        count = ok.sum(axis=0).astype(float)
        total = np.nansum(block, axis=0)
        mean = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
        m2 = np.nansum((block - mean) ** 2, axis=0)
        low = np.where(count > 0, np.fmin.reduce(np.where(ok, block, np.inf), axis=0), np.inf)
        high = np.where(count > 0, np.fmax.reduce(np.where(ok, block, -np.inf), axis=0), -np.inf)
        return count, mean, m2, total, low, high


def _on_grid(x0, xs):
    """For every file: are its x values those of x0 (as _same_grid)?"""
    if all(x is x0 for x in xs):
        return np.ones(len(xs), dtype=bool)
    xv = rows_view(xs) if len(xs) > 1 else None
    if xv is not None and xv.shape[1:] == x0.shape:
        xv = np.asarray(xv, dtype=float)
        ok = (xv == x0).all(axis=1)
        if not ok.all():
            ok |= np.isclose(xv, x0, equal_nan=True).all(axis=1)
        return ok
    x0f = x0
    return np.array([_same_grid(x0f, np.asarray(x, dtype=float)) for x in xs], dtype=bool)


def accumulate(x0, xs, rows, progress=None, block_bytes=4_000_000):
    """Running statistics of the rows (resampled onto x0).

    Rows are processed in blocks (a few NumPy calls per block instead of per file),
    so many small files are fast; memory stays bounded by block_bytes. Rows that
    are consecutive rows of one array and already on the grid x0 are used directly.
    Returns (count, mean, m2, total, minimum, maximum) per point; partial results
    of different file sets can be combined with merge_accumulated().
    progress(n): optional, called with the number of files done since the last call.
    """
    x0 = np.asarray(x0, dtype=float)
    m = x0.size
    result = (np.zeros(m), np.zeros(m), np.zeros(m), np.zeros(m), np.full(m, np.inf), np.full(m, -np.inf))
    per_block = max(1, int(block_bytes // max(m * 8, 1)))
    xs, rows = list(xs), list(rows)
    whole = rows_view(rows) if len(rows) > 1 else None
    if whole is not None and whole.shape[1:] == (m,):
        on_grid = _on_grid(x0, xs)
    else:
        whole, on_grid = None, np.zeros(len(rows), dtype=bool)
    block = []
    k = 0
    while k < len(rows):
        if on_grid[k]:  # a run of rows on the grid: blocks straight from the stacked array
            end = k
            while end < len(rows) and on_grid[end] and end - k < per_block:
                end += 1
            result = merge_accumulated(result, _block_stats(np.asarray(whole[k:end], dtype=float)))
            if progress is not None:
                progress(end - k)
            k = end
            continue
        block.append(resample(x0, xs[k], rows[k]))
        if len(block) >= per_block:
            result = merge_accumulated(result, _block_stats(stack_rows(block)))
            block = []
        if progress is not None:
            progress(1)
        k += 1
    if block:
        result = merge_accumulated(result, _block_stats(stack_rows(block)))
    return result


def merge_accumulated(a, b):
    """Combine two results of accumulate() (Chan et al.)."""
    na, ma, m2a, ta, lowa, higha = a
    nb, mb, m2b, tb, lowb, highb = b
    n = na + nb
    delta = mb - ma
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = ma + delta * np.divide(nb, n, out=np.zeros_like(n), where=n > 0)
        m2 = m2a + m2b + delta ** 2 * np.divide(na * nb, n, out=np.zeros_like(n), where=n > 0)
    return n, mean, m2, ta + tb, np.fmin(lowa, lowb), np.fmax(higha, highb)


def finish_accumulated(acc, how):
    """(y, band_low, band_high) from accumulate() results."""
    count, mean, m2, total, low, high = acc
    empty = count == 0
    with np.errstate(invalid="ignore", divide="ignore"):
        y = np.where(empty, np.nan, total if how == "sum" else mean)
        if how == "mean_std":
            s = np.sqrt(np.where(empty, np.nan, m2 / np.where(empty, 1, count)))
            return y, y - s, y + s
        if how == "minmax":
            return y, np.where(empty, np.nan, low), np.where(empty, np.nan, high)
    return y, None, None


def aggregate(xs, rows, how="mean", grid="first", accumulate_fn=None):
    """One curve from the rows of several files.

    how:  "mean", "mean_std" (band: mean +- standard deviation), "median",
          "minmax" (mean, band: minimum .. maximum) or "sum".
    grid: the x of the result - "first" (x of the first file), "union" (common x
          over all files' ranges), "overlap" (common x where all files have data)
          or "bins" (all points averaged in x bins, no interpolation).
    Other x grids are interpolated; where a file has no data it does not count.
    accumulate_fn: optional replacement for accumulate() (e.g. a parallel one).
    Returns (x, y, band_low, band_high); the band is (None, None) if there is none.
    """
    if grid == "bins":
        return bin_rows(xs, rows, how)
    x0 = np.asarray(xs[0], dtype=float) if grid == "first" else common_grid(xs, grid)
    if how == "median":  # needs all values at once
        stack = np.vstack([resample(x0, x, r) for x, r in zip(xs, rows)])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # columns that are all NaN
            return x0, np.nanmedian(stack, axis=0), None, None
    acc = (accumulate_fn or accumulate)(x0, xs, rows)
    y, low, high = finish_accumulated(acc, how)
    return x0, y, low, high


def heatmap(ax, xs, rows, y, equal_height=False, log=False, duplicates="split", **kwargs):
    """Draw row i along x = xs[i] as a horizontal strip at height y[i].

    equal_height: False - strips stretch to meet their neighbours;
                  True  - all strips equally thick, gaps stay empty.
    log:          logarithmic y axis.
    duplicates:   rows with the same y value: "split" (share the strip),
                  "mean", "median", "first" or "last" (in the order given).
    kwargs go to pcolormesh (cmap, norm, ...). Returns the last mesh.
    """
    groups = {}  # y value -> row indices, in the order given
    for i, value in enumerate(np.asarray(y, dtype=float)):
        groups.setdefault(float(value), []).append(i)
    centers = np.array(sorted(groups))
    c = np.log10(centers) if log else centers
    if equal_height:
        h = float(np.min(np.diff(c))) if c.size > 1 else 1.0
        lo, hi = c - h / 2, c + h / 2
    else:
        e = edges(c)
        lo, hi = e[:-1], e[1:]
    if log:
        lo, hi = 10**lo, 10**hi

    strips = []  # (x, values, bottom, top)
    for k, value in enumerate(centers):
        idx = groups[value]
        if len(idx) == 1 or duplicates in ("first", "last"):
            i = idx[-1] if duplicates == "last" else idx[0]
            strips.append((xs[i], rows[i], lo[k], hi[k]))
        elif duplicates in ("mean", "median"):
            row = combine_rows([xs[i] for i in idx], [rows[i] for i in idx], duplicates)
            strips.append((xs[idx[0]], row, lo[k], hi[k]))
        else:  # split the strip between the rows
            b = (np.geomspace if log else np.linspace)(lo[k], hi[k], len(idx) + 1)
            strips += [(xs[i], rows[i], b[m], b[m + 1]) for m, i in enumerate(idx)]

    x0 = np.asarray(strips[0][0], dtype=float)
    same_x = all(s[0] is strips[0][0] or (np.shape(s[0]) == x0.shape and np.allclose(s[0], x0, equal_nan=True))
                 for s in strips)
    contiguous = all(np.isclose(a[3], b[2]) for a, b in zip(strips, strips[1:]))
    if same_x and contiguous:  # one grid
        yedges = [s[2] for s in strips] + [strips[-1][3]]
        values = stack_rows([np.asarray(s[1], dtype=float) for s in strips])
        xe = edges(x0)
        if not log and np.all(np.diff(xe) > 0):  # drawn as an image: far faster than cell by cell
            kw = {k: v for k, v in kwargs.items() if k not in ("shading", "edgecolors", "linewidth", "rasterized")}
            mesh = ax.pcolorfast(xe, np.asarray(yedges, dtype=float), values, **kw)
        else:
            mesh = ax.pcolormesh(xe, yedges, values, shading="flat", **kwargs)
    else:  # different x grids or gaps: one mesh per strip
        for x, r, bottom, top in strips:
            mesh = ax.pcolormesh(edges(x), [bottom, top], np.asarray(r, dtype=float)[None, :],
                                 shading="flat", **kwargs)
    if log:
        ax.set_yscale("log")
    ax.set_ylim(strips[0][2], strips[-1][3])
    return mesh
