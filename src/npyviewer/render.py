"""Drawing the custom figure with matplotlib (no Qt in here).

Input: the plot variables and, for every included file, a dict of evaluated
values ``{variable name: value or Exception}``.
"""

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import matplotlib
import warnings

import numpy as np

from . import layout
from .drawing import MIN_POINTS, _has_markers, _monotonic_x, add_line, add_rows, reduce_rows
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LogNorm, Normalize
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpecFromSubplotSpec

from . import heatmap_core
from . import overlays
from .plotspec import FORCED_HEATMAPS, HEATMAPS, MARKS, Variable

STYLES = {
    "Lines": dict(ls="-"),
    "Markers": dict(ls="none", marker=".", ms=4),
    "Lines + markers": dict(ls="-", marker=".", ms=4),
}
LINESTYLES = ["-", "--", ":", "-."]
COMPLEX_MODES = ["Re & Im", "Abs", "Phase", "Re", "Im"]
FILE_COLOR_MODES = ["Auto", "Cycle", "Colormap"]
HEAT_ROW_MODES = ["Fill gaps", "Equal height"]
HEAT_DUPLICATE_MODES = {  # label -> heatmap_core.heatmap(duplicates=...)
    "Split row": "split", "Average": "mean", "Median": "median",
    "First file": "first", "Last file": "last",
}
FAVOURITE_CMAPS = ["viridis", "plasma", "inferno", "magma", "cividis", "turbo",
                   "RdBu_r", "coolwarm", "seismic", "twilight", "gray"]
MAX_LEGEND_ENTRIES = 12
LEGEND_BEST_MAX_POINTS = 20_000
PAGES = {  # name -> (width, height) in cm; None: the window
    "Window": None, "Auto (as large as needed)": None, "1 column (8.6 \u00d7 6.5 cm)": (8.6, 6.5), "2 columns (17.8 \u00d7 11 cm)": (17.8, 11.0),
    "A4 page width (16 \u00d7 10 cm)": (16.0, 10.0), "Slide 16:9 (25.4 \u00d7 14.3 cm)": (25.4, 14.3),
    "Poster panel (30 \u00d7 20 cm)": (30.0, 20.0), "Custom": "custom"}
SPACINGS = {  # name -> constrained layout (w_pad, h_pad in inches, wspace, hspace as fractions)
    "Tight": (1 / 72, 1 / 72, 0.0, 0.0), "Normal": (3 / 72, 3 / 72, 0.02, 0.02),
    "Loose": (6 / 72, 6 / 72, 0.05, 0.05), "Very loose": (10 / 72, 10 / 72, 0.1, 0.1)}
AUTO_PAGE = "Auto (as large as needed)"  # the window's size, grown by textfit until the texts fit
TEXT_SIZES = ["auto", "6", "7", "8", "9", "10", "11", "12", "14", "16", "18", "20"]


def page_size_cm(opts) -> tuple | None:
    """The figure's size in cm, or None for the window's size."""
    size = PAGES.get(getattr(opts, "page", "Window"))
    if size == "custom":
        return (max(2.0, float(opts.page_w)), max(2.0, float(opts.page_h)))
    return size


def apply_text_and_spacing(fig, opts) -> None:
    """Base text size (everything scales with it) and the room between subplots."""
    size = float(getattr(opts, "text_size", 0) or 0)
    if size > 0 and abs(size - 10.0) > 1e-6:
        from matplotlib.text import Text
        factor = size / 10.0
        for t in fig.findobj(Text):
            if t is fig.patch:
                continue
            t.set_fontsize(t.get_fontsize() * factor)
        from .textfit import all_axes
        for ax in all_axes(fig):  # tick labels are made while drawing: their size as a setting
            labelsize = 10.0 * factor
            ax.tick_params(labelsize=labelsize)
            ax.xaxis.offsetText.set_fontsize(labelsize)
            ax.yaxis.offsetText.set_fontsize(labelsize)
    engine = fig.get_layout_engine()
    pads = SPACINGS.get(getattr(opts, "spacing", "Normal"))
    if engine is not None and pads is not None and hasattr(engine, "set"):
        try:
            engine.set(w_pad=pads[0], h_pad=pads[1], wspace=pads[2], hspace=pads[3])
        except TypeError:
            pass  # above this, legends go to a fixed corner (placing them is slow)

EMPTY_TEXT = (
    "Nothing to plot yet.\n\n"
    "Right-click an item in the tree → 'Use as X axis' / 'Plot in new subplot'\n"
    "(or select it and press X / P / C), and add computed values in the Plot setup."
)

Results = list[tuple[str, dict[str, Any]]]  # (file label, values) per included file


@dataclass
class PlotOptions:
    grid: bool = True
    legend: bool = True
    logx: bool = False
    logy: bool = False
    style: str = "Lines"
    complex_mode: str = "Re & Im"
    cmap: str = "viridis"
    cmap_reverse: bool = False
    file_colors: str = "Auto"
    robust: bool = False      # colour limits from 2nd-98th percentile
    log_color: bool = False
    heat_rows: str = "Fill gaps"  # heatmap rows on a value axis: stretch to meet, or equal height
    heat_duplicates: str = "Split row"  # heatmap rows with the same y value
    share_x_all: bool = False  # one x range for every subplot (default: shared per column)
    share_y_all: bool = False  # one y range for every subplot
    layout: dict = field(default_factory=dict)  # free subplot layout (layout.py); empty: Row/Col grid
    split_share_y: bool = True  # panels of a split subplot (Variable.split) share their y range
    split_share_x: bool = False  # ... and their x range (off: e.g. spectra around different frequencies)
    page: str = "Window"        # figure size: the window, a preset (PAGES) or "Custom" (page_w x page_h cm)
    page_w: float = 16.0
    page_h: float = 10.0
    text_size: float = 0.0      # base text size in pt (0: matplotlib's 10)
    spacing: str = "Normal"     # room between subplots (SPACINGS)
    avoid_overlaps: bool = True  # textfit.fix while drawing

    def colormap(self):
        cmap = matplotlib.colormaps[self.cmap]
        return cmap.reversed() if self.cmap_reverse else cmap


def all_colormaps() -> list[str]:
    others = sorted((c for c in matplotlib.colormaps if not c.endswith("_r")), key=str.lower)
    return FAVOURITE_CMAPS + [c for c in others if c not in FAVOURITE_CMAPS]


# ----------------------------------------------------------------- helpers ---
def _err(value: Exception) -> str:
    return f"{type(value).__name__}: {value}"


def _numeric(value: Any, complex_mode: str, for_image: bool = False) -> np.ndarray:
    if isinstance(value, Exception):
        raise ValueError(_err(value))
    if value is None:
        raise ValueError("no value")
    a = np.asarray(value)
    if a.dtype.kind not in "biufc":
        raise TypeError(f"not numeric (dtype {a.dtype})")
    if a.dtype.kind == "b":
        a = a.astype(np.uint8)
    if a.dtype.kind == "c" and for_image:
        a = {"Phase": np.angle, "Re": np.real, "Im": np.imag}.get(complex_mode, np.abs)(a)
    return a


def _x_for(value: Any) -> np.ndarray:
    if isinstance(value, Exception):
        raise ValueError(f"X: {_err(value)}")
    x = np.asarray(value).squeeze()
    if x.ndim != 1 or x.dtype.kind not in "biufM":
        raise ValueError(f"X must be a 1-D numeric array (got shape {x.shape}, {x.dtype})")
    return x


def _scalar_per_file(name: str, results: Results) -> tuple[list[float] | None, str | None]:
    """One float per file from variable `name`, or (None, error message)."""
    out = []
    for label, values in results:
        if name not in values:
            return None, f"'{name}' is not a variable in the Plot setup"
        v = values[name]
        try:
            if isinstance(v, Exception):
                raise ValueError(_err(v))
            a = np.asarray(v)
            if a.size != 1 or a.dtype.kind not in "biuf":
                raise ValueError(f"must be a single number, got shape {a.shape} {a.dtype}")
            f = float(a.reshape(()))
            if not np.isfinite(f):
                raise ValueError(f"is {f}")
            out.append(f)
        except Exception as e:  # noqa: BLE001
            return None, f"'{name}' in {label}: {e}"
    return out, None


def _file_values(fvar: Variable | None, results: Results) -> tuple[list[float] | None, str | None]:
    if fvar is None:
        return None, None
    vals, err = _scalar_per_file(fvar.name, results)
    return vals, (f"File value {err}" if err else None)


def _file_colors(n: int, opts: PlotOptions, fvals: list[float] | None):
    """Colour per file, and (norm, cmap) if a colormap was used."""
    mode = opts.file_colors
    if mode == "Auto":
        mode = "Colormap" if n > 10 else "Cycle"
    if n <= 1 or mode == "Cycle":
        return [f"C{i % 10}" for i in range(n)], None
    cmap = opts.colormap()
    values = fvals if fvals is not None else list(range(n))
    lo, hi = min(values), max(values)
    norm = Normalize(lo, hi if hi > lo else lo + 1)
    rgba = cmap(norm(np.asarray(values, dtype=float)))  # all at once
    return [tuple(c) for c in rgba], (norm, cmap)


def _limits(values: np.ndarray, robust: bool, log: bool) -> tuple[float, float]:
    v = values[np.isfinite(values)]
    if log:
        v = v[v > 0]
    if v.size == 0:
        return (1.0, 10.0) if log else (0.0, 1.0)
    lo, hi = (np.percentile(v, [2, 98]) if robust else (v.min(), v.max()))
    if hi <= lo:
        hi = lo + (abs(lo) * 0.01 or 1.0)
    return float(lo), float(hi)


# -------------------------------------------------------------- line plots ---
def _plot_lines(ax, name, value, x, style, opts, color=None, ls=None, suffix="", exact=False):
    """exact: `name` is the user's legend text - used as it is (no [j], Re / Im prefixes)."""
    y = _numeric(value, opts.complex_mode)
    label = name + suffix
    if y.ndim == 0:
        y = np.abs(y) if y.dtype.kind == "c" else y
        ax.axhline(float(y), label=label, color=color or "0.3", ls=ls or ":")
        return
    if y.ndim > 2:
        raise ValueError(f"shape {y.shape}: only 1-D or 2-D data can be drawn as lines")
    if y.ndim == 1:
        y, labels = y[:, None], [label]
    else:
        if x is not None:
            if y.shape[0] != len(x) and y.shape[1] == len(x):
                y = y.T
        elif y.shape[0] < y.shape[1]:
            y = y.T
        labels = [label if exact and j == 0 else "_nolegend_" if exact else f"{name}[{j}]{suffix}"
                  for j in range(y.shape[1])]
    xs = x if x is not None else np.arange(y.shape[0])
    if len(xs) != y.shape[0]:
        raise ValueError(f"length {y.shape[0]} does not match X length {len(xs)}")

    kw = dict(style)
    if ls is not None and kw.get("ls") != "none":
        kw["ls"] = ls
    if color is not None:
        kw["color"] = color
    mode = opts.complex_mode
    for j, lab in enumerate(labels):
        col = y[:, j]
        if col.dtype.kind != "c":
            add_line(ax, xs, col, label=lab, **kw)
        elif mode == "Re & Im":
            line = add_line(ax, xs, col.real, label=lab if exact else f"Re {lab}", **kw)
            dashed = {**kw, "color": line.get_color(), "alpha": 0.6}
            if dashed.get("ls") != "none":
                dashed["ls"] = "--"
            add_line(ax, xs, col.imag, label="_nolegend_" if exact else f"Im {lab}", **dashed)
        else:
            f = {"Abs": np.abs, "Phase": np.angle, "Re": np.real, "Im": np.imag}[mode]
            prefix = {"Abs": "|·| ", "Phase": "arg ", "Re": "Re ", "Im": "Im "}[mode]
            add_line(ax, xs, f(col), label=lab if exact else prefix + lab, **kw)


def column_x(variables: list[Variable], col: int) -> Variable | None:
    """The X variable of a column (a column without its own X uses the first X)."""
    first_x = next((v for v in variables if v.role == "x"), None)
    return next((v for v in variables if v.role == "x" and v.col == col), first_x)


def xs_for(results: Results, xvar: Variable | None) -> list:
    """x array (or Exception, or None for 'index') of every file."""
    out = []
    for _, values in results:
        try:
            out.append(None if xvar is None else _x_for(values.get(xvar.name)))
        except Exception as e:  # noqa: BLE001
            out.append(e)
    return out


def heat_value(var: Variable, results: Results):
    """(the 2-D array a variable shows as a heatmap, note) - or (None, None)."""
    Z, note, _ = heat_data(var, results)
    return Z, note


def heat_data(var: Variable, results: Results):
    """(the 2-D array a variable shows as a heatmap, note, the results its rows stand for)
    - or (None, note or None, results).

    Style "Lines / heatmap" (automatic): a heatmap for ONE 2-D array - the same for all files
    (fstack(y), any computation over files) or the value of the only file. Groups
    (fstack(y, by=...)) give one array per group: the first is shown.
    Style "Heatmap": also the 1-D arrays of the files (or of the groups, e.g. fmean(y, by=T))
    stacked as rows - their y then comes from those files' / groups' values.
    Style "Lines": never a heatmap."""
    display = getattr(var, "display", "lines")
    if not results or display == "line":
        return None, None, results
    Z, note = _auto_heat_value(var, results)
    if Z is not None or display not in FORCED_HEATMAPS:
        return Z, note, results
    return _stacked_rows(var, results)


def _stacked_rows(var: Variable, results: Results):
    """Style "Heatmap" for 1-D arrays: one row per file (or per group of files sharing one
    array, e.g. fmean(y, by=T)): (Z, None, results of the rows) or (None, message, results)."""
    if len(results) < 2 or _shared_value(var.name, results) is not None:
        return None, (f"{var.name}: Heatmap needs a 2-D array, or a 1-D array per file "
                      "(one row per file)"), results
    distinct = _distinct(var.name, results)
    rows = [results[i] for i, _ in distinct] if distinct is not None else list(results)
    arrays = []
    for label, values in rows:
        v = values.get(var.name)
        if isinstance(v, Exception):
            return None, f"{var.name} [{label}]: {v}", results
        a = np.asarray(v)
        if a.ndim != 1:
            return None, f"{var.name}: Heatmap of the files' values needs a 1-D array per file (shape {a.shape})", results
        arrays.append(a)
    if len({len(a) for a in arrays}) != 1:
        return None, f"{var.name}: the files' arrays differ in length - no heatmap of them", results
    if len(arrays) < 2 or len(arrays[0]) < 2:
        return None, f"{var.name}: too few values for a heatmap", results
    return np.stack(arrays), None, rows


def _auto_heat_value(var: Variable, results: Results):
    if not results:
        return None, None
    v = _shared_value(var.name, results)
    note = None
    if v is None:
        if len(results) == 1:
            v = results[0][1].get(var.name)
        else:
            distinct = _distinct(var.name, results)
            if distinct is not None:
                first = results[distinct[0][0]][1].get(var.name)
                if _is_map(first):
                    v = first
                    note = (f"{var.name}: {len(distinct)} different 2-D arrays (groups) - showing the first; "
                            "Layout → repeat per group shows each")
    return (v, note) if _is_map(v) else (None, None)


def _is_map(v) -> bool:
    return isinstance(v, np.ndarray) and v.ndim == 2 and v.shape[0] > 1 and v.shape[1] > 1


def coordinates(name: str, results: Results, nr: int, nc: int):
    """Positions from a variable for a heatmap of nr x nc: ("1d", array) for one value
    per column / row, ("2d", array of nr x nc) for every point - or ("error", message).

    The same value for all files is taken as it is; values per file stand for the rows
    (one file = one row of fstack(...)): a number per file gives one per row, arrays
    per file give a position for every point (unless they are all the same)."""
    shared = _shared_value(name, results)
    if shared is not None:
        a = np.asarray(shared)
        if a.ndim == 2 and a.shape == (nr, nc):
            return "2d", a.astype(float)
        if a.ndim == 1:
            return "1d", a.astype(float)
        if a.ndim == 0:
            return "error", (f"{name}: one value for all rows - give one per row, e.g. a number per file "
                             f"or fstack(...)")
        return "error", f"{name}: shape {a.shape} fits neither {nr} x {nc} nor one value per row / column"
    values = []
    for label, vals in results:
        v = vals.get(name, KeyError(f"no variable {name!r}"))
        if isinstance(v, Exception):
            return "error", f"{name} [{label}]: {_err(v)}"
        values.append(v)
    first = np.asarray(values[0])
    if len(values) == 1:
        if first.ndim in (1, 2):
            return ("1d" if first.ndim == 1 else "2d"), first.astype(float)
        return "error", f"{name}: a single number cannot place a heatmap"
    if all(np.ndim(v) == 0 for v in values):
        return "1d", np.array([float(np.asarray(v).reshape(())) for v in values])
    if first.ndim != 1 or any(np.shape(v) != first.shape for v in values):
        return "error", f"{name}: the files' values have different shapes"
    stack = heatmap_core.known_rows_view(values)
    if stack is None:
        stack = np.vstack(values)
    if bool(np.all(stack == stack[0])):  # every file the same (e.g. one frequency axis): 1-D
        return "1d", stack[0].astype(float)
    if len(values) != nr or first.size != nc:
        return "error", (f"{name}: differs between files, but the heatmap has {nr} rows of {nc} "
                         f"(not one row of {first.size} per file)")
    return "2d", stack.astype(float, copy=False)  # (rows of the shared stack: helpers read it in place)


def _reduce_mesh(Z, X, Y, max_rows: int = 1500, max_cols: int = 2000):
    """Block means: a mesh with millions of cells is drawn coarser (the screen cannot show more)."""
    nr, nc = Z.shape
    fr, fc = -(-nr // max_rows), -(-nc // max_cols)
    if fr == 1 and fc == 1:
        return Z, X, Y
    r, c = (nr // fr) * fr, (nc // fc) * fc

    def blocks(a):
        return a[:r, :c].reshape(r // fr, fr, c // fc, fc)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return (np.nanmean(blocks(Z), axis=(1, 3)), blocks(X).mean(axis=(1, 3)), blocks(Y).mean(axis=(1, 3)))


def _colorbar_beside(fig, ax, mappable, label, extra_axes=()):
    """A colour bar right of ax, as a child of ax with a fixed width in inches. The layout
    reserves its room without a grid cell of its own - a grid cell per colour bar makes
    matplotlib's constrained layout much slower with many heatmaps (and misplaces
    fig.colorbar(ax=...) in nested grids)."""
    if extra_axes:  # heatmap + projections: beside the right projection too
        return fig.colorbar(mappable, ax=[ax, *extra_axes], label=label)
    from matplotlib.transforms import Bbox
    cax = ax.inset_axes([1.02, 0.0, 0.04, 1.0])

    def beside(_cax, _renderer, ax=ax):
        box = ax.get_position(original=False)
        width_in = max(fig.get_figwidth(), 0.5)
        return Bbox.from_bounds(box.x1 + 0.07 / width_in, box.y0, 0.11 / width_in, box.height)
    cax.set_axes_locator(beside)
    ax._npyviewer_cax = cax
    return fig.colorbar(mappable, cax=cax, label=label)


# larger heatmaps are drawn by the helper processes (drawing.MeshLayer): cells per heatmap, for
# rows on one x grid (an image - cheap) and for a position per point (a mesh - every cell a polygon)
MESH_LAYER_CELLS = 100_000
MESH_LAYER_CELLS_2D = 20_000


def _plot_heatmap(fig, ax, var, results, xvar, opts, layers: bool = False) -> list[str]:
    """One 2-D array (heat_value) as a heatmap. x: the subplot's X - one value per column,
    or a position for every point; y: var.heat_y likewise (empty: the row number).
    1-D positions on both axes: rows as strips (Heatmap rows / Same y options); any
    2-D positions: every point at its own place (pcolormesh)."""
    Z, note, results = heat_data(var, results)  # (results: what the rows stand for - files or groups)
    errors = [note] if note else []
    if Z is None:
        return errors or [f"{var.name}: no 2-D value to draw as a heatmap"]
    Z = _numeric(Z, opts.complex_mode, for_image=True).astype(float, copy=False)
    nr, nc = Z.shape
    if xvar is None:
        xk, X, xlabel = "1d", np.arange(nc, dtype=float), "column"
    else:
        xk, X = coordinates(xvar.name, results, nr, nc)
        xlabel = xvar.name
        if xk == "1d" and len(X) != nc:
            if len(X) == nr:  # the X fits the other axis: transposed
                Z, (nr, nc) = Z.T, (nc, nr)
            else:
                xk, X = "error", f"{xvar.name}: {len(X)} values for {nc} columns"
        if xk == "error":
            errors.append(f"x: {X} - using column numbers")
            xk, X, xlabel = "1d", np.arange(nc, dtype=float), "column"
    source = var.heat_y if var.heat_y and not var.heat_y.startswith(":") else ""
    if source:
        yk, Y = coordinates(source, results, nr, nc)
        if yk == "1d" and len(Y) != nr:
            yk, Y = "error", f"{source}: {len(Y)} values for {nr} rows"
        if yk == "error":
            errors.append(f"y: {Y} - using row numbers")
            source = ""
    if not source:
        yk, Y = "1d", np.arange(nr, dtype=float)
    ylabel = source or "row"
    cmap = opts.colormap()
    vmin, vmax = _limits(Z, opts.robust, opts.log_color)
    norm = LogNorm(vmin, vmax) if opts.log_color else Normalize(vmin, vmax)
    log_y = opts.logy and bool(source) and bool(np.all(np.asarray(Y) > 0))
    limit = MESH_LAYER_CELLS if (xk == "1d" and yk == "1d") else MESH_LAYER_CELLS_2D
    if layers and Z.size > limit and bool(np.isfinite(X).all()) and bool(np.isfinite(Y).all()):
        from .drawing import MeshLayer
        if log_y:
            ax.set_yscale("log")
        MeshLayer(ax, Z, X, Y, cmap, norm, equal=opts.heat_rows == "Equal height" and bool(source),
                  logy=log_y, duplicates=HEAT_DUPLICATE_MODES.get(opts.heat_duplicates, "split"))
        mesh = ScalarMappable(norm=norm, cmap=cmap)
    elif xk == "1d" and yk == "1d":
        rows = list(Z)
        mesh = heatmap_core.heatmap(ax, [X] * nr, rows, Y, equal_height=opts.heat_rows == "Equal height" and bool(source),
                                    log=log_y, duplicates=HEAT_DUPLICATE_MODES.get(opts.heat_duplicates, "split"),
                                    cmap=cmap, norm=norm)
    else:
        Xb = np.broadcast_to(X, Z.shape) if xk == "1d" else X
        Yb = np.broadcast_to(np.asarray(Y)[:, None], Z.shape) if yk == "1d" else Y
        if not (np.isfinite(Xb).all() and np.isfinite(Yb).all()):
            return errors + [f"{var.name}: x / y positions contain NaN or inf"]
        Zr, Xr, Yr = _reduce_mesh(Z, np.asarray(Xb, dtype=float), np.asarray(Yb, dtype=float))
        mesh = ax.pcolormesh(Xr, Yr, Zr, shading="nearest", cmap=cmap, norm=norm, rasterized=True)
        if log_y:
            ax.set_yscale("log")
    proj = getattr(ax, "_npyviewer_proj", None)
    if proj is not None and var.display == "heatmap_proj":
        errors += _plot_projections(proj, var, Z, X, Y, opts)
        _colorbar_beside(fig, ax, mesh, var.name, extra_axes=(proj[1],))
    else:
        _colorbar_beside(fig, ax, mesh, var.name)
    ax.set_ylabel(ylabel)
    return errors


def _plot_projections(proj, var, Z, X, Y, opts) -> list[str]:
    """Above the heatmap: the mean over its rows along x; to its right: the mean of
    every row (at the row's y position)."""
    top, right = proj
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            along_x = np.nanmean(Z, axis=0)
            per_row = np.nanmean(Z, axis=1)
            x0 = X if np.ndim(X) == 1 else np.nanmean(X, axis=0)
            y0 = np.asarray(Y) if np.ndim(Y) == 1 else np.nanmean(Y, axis=1)
        add_line(top, np.asarray(x0, dtype=float), along_x, color="C0", lw=1.2)
        order = np.argsort(y0, kind="stable")
        right.plot(per_row[order], y0[order], color="C0", lw=1.2, marker="." if len(order) < 60 else "")
        top.set_ylabel("mean", fontsize="small")
        right.set_xlabel("mean", fontsize="small")
        for a in (top, right):
            a.tick_params(labelsize="small")
            if opts.grid:
                a.grid(True, alpha=0.3)
        return []
    except Exception as e:  # noqa: BLE001
        return [f"{var.name} projections: {e}"]


# ------------------------------------------------------------------ figure ---
MANY_FILES = 40  # from this many files, per-file lines are drawn as one collection


class RenderCancelled(Exception):
    """Drawing was cancelled (render(cancelled=...))."""


def _plot_many(ax, var, vi, results, xs, colors, style, opts, errors, cancelled, layers=False) -> bool:
    """All files' lines of a variable as one LineCollection; False if not possible
    (2-D values, Re & Im, markers...) - then they are drawn one by one."""
    if _has_markers(style):
        return False
    f = {"Abs": np.abs, "Phase": np.angle, "Re": np.real, "Im": np.imag}.get(opts.complex_mode, np.abs)
    px, py, pc = [], [], []
    for fi, (label, values) in enumerate(results):
        if cancelled is not None and fi % 500 == 0 and cancelled():
            raise RenderCancelled()
        try:
            if isinstance(xs[fi], Exception):
                raise xs[fi]
            y = _numeric(values.get(var.name), opts.complex_mode)
            if y.ndim != 1:
                return False
            if y.dtype.kind == "c":
                if opts.complex_mode == "Re & Im":
                    return False  # two lines per file: drawn one by one
                y = f(y)
            x = xs[fi] if xs[fi] is not None else np.arange(y.size)
            if len(x) != y.size:
                raise ValueError(f"length {y.size} does not match X length {len(x)}")
            px.append(x)
            py.append(y)
            pc.append(colors[fi])
        except Exception as e:  # noqa: BLE001
            errors.append(f"{var.name} [{label}]: {e}")
    if not py:
        return True
    kw = dict(style)
    if kw.get("ls") != "none":
        kw["ls"] = LINESTYLES[vi % len(LINESTYLES)]
    use_layer = layers and not opts.logx and not opts.logy  # images are made for linear axes
    return add_rows(ax, px, py, pc, layer=use_layer, **kw) is not None


def _distinct(name: str, results: Results):
    """[(index of a file, how many files share its value)] if several files share one
    value object (groups, e.g. fmean(y, by=T)) - else None."""
    if len(results) < 2:
        return None
    seen, order = {}, []
    for k, (_, values) in enumerate(results):
        v = values.get(name)
        key = id(v) if isinstance(v, (np.ndarray, np.generic)) else ("file", k)
        if key in seen:
            seen[key][1] += 1
        else:
            seen[key] = [k, 1]
            order.append(key)
    if len(order) == len(results):
        return None
    return [tuple(seen[key]) for key in order]


def _shared_value(name: str, results: Results):
    """The value if it is one and the same array for every file (and there are several)."""
    if len(results) < 2:
        return None
    first = results[0][1].get(name)
    if not isinstance(first, (np.ndarray, np.generic)):
        return None
    return first if all(values.get(name) is first for _, values in results) else None


def _x_values(xvar, results) -> list:
    xs: list[Any] = []
    for _, values in results:
        try:
            xs.append(None if xvar is None else _x_for(values.get(xvar.name)))
        except Exception as e:  # noqa: BLE001
            xs.append(e)
    return xs


class _Ctx:
    """What every subplot needs (one figure)."""

    def __init__(self, **kw):
        self.__dict__.update(kw)


def _new_axes(fig, slot, members):
    """Axes for a subplot slot (with projection axes if a member wants them)."""
    if any(v.display == "heatmap_proj" for v in members):
        sub = slot.subgridspec(2, 2, width_ratios=[4, 1], height_ratios=[1, 4])
        host = layout.figure_of(slot, fig)
        ax = host.add_subplot(sub[1, 0])
        top = host.add_subplot(sub[0, 0], sharex=ax)
        right = host.add_subplot(sub[1, 1], sharey=ax)
        top.tick_params(labelbottom=False)
        right.tick_params(labelleft=False)
        ax._npyviewer_proj = (top, right)
        return ax
    return layout.figure_of(slot, fig).add_subplot(slot)


def _subset(ctx, idx: list[int]):
    """The context for some of the files only (split panels, Variable.only)."""
    sub = _Ctx(**ctx.__dict__)
    sub.results = [ctx.results[i] for i in idx]
    sub.nfiles = len(idx)
    sub.colors = [ctx.colors[i] for i in idx]
    sub.fvals = [ctx.fvals[i] for i in idx] if ctx.fvals is not None else None
    sub.is_subset = True
    return sub


def _true_files(name: str, results: Results) -> tuple[list[int], list[str]]:
    """Indices of the files where variable `name` is true (Variable.only)."""
    idx, errors = [], []
    for k, (label, values) in enumerate(results):
        v = values.get(name, KeyError(f"no variable {name!r}"))
        if isinstance(v, Exception):
            errors.append(f"only {name}: {v}")
            continue
        if np.size(v) != 1:
            errors.append(f"only {name}: needs one True/False per file (e.g. freq == 145000)")
            continue
        if bool(np.asarray(v).reshape(())):
            idx.append(k)
    return idx, _counted(errors)


def _counted(errors: list[str]) -> list[str]:
    """Repeated messages once, with how many files had them."""
    counts: dict[str, int] = {}
    for e in errors:
        counts[e] = counts.get(e, 0) + 1
    return [e + (f" ({n} files)" if n > 1 else "") for e, n in counts.items()]


def split_groups(name: str, results: Results) -> tuple[list[tuple[str, list[int]]], list[str]]:
    """[(panel title, file indices)] for the groups of files with the same value of
    variable `name` (sorted by value), and errors. Files whose value is None are left
    out - that is how groups are chosen: run = folder if folder in ("a", "b") else None."""
    from . import fileagg
    keys, values, errors = [], [], []
    for k, (label, vals) in enumerate(results):
        v = vals.get(name, KeyError(f"no variable {name!r}"))
        if isinstance(v, Exception):
            errors.append(f"split by {name}: {v}")
            continue
        if v is None:
            continue
        keys.append(k)
        values.append(v)
    members: dict = {}
    for k, v in zip(keys, values):
        members.setdefault(fileagg.group_key(v), []).append(k)
    out = [(f"{name} = {fileagg.group_label(v)}", members[key]) for key, v, _ in fileagg.groups_of(values)]
    return out, _counted(errors)


def _draw_members(fig, ax, members, xvar, xs, ctx, vi0: int = 0):
    """Draw the variables of one subplot (or of its second y axis): (heatmaps, line variables, errors).
    Variables with `only` set are drawn for their files only."""
    filters = [getattr(v, "only", "") or "" for v in members]
    if not any(filters):
        return _draw_core(fig, ax, members, xvar, xs, ctx, vi0)
    heat_all, lines_all, errors = [], [], []
    for f in dict.fromkeys(filters):
        group = [v for v, g in zip(members, filters) if g == f]
        sub, sxs = ctx, xs
        if f:
            idx, errs = _true_files(f, ctx.results)
            errors += list(dict.fromkeys(errs))
            if not idx:
                errors.append(f"{', '.join(v.name for v in group)}: no file where {f} is true")
                continue
            sub, sxs = _subset(ctx, idx), [xs[i] for i in idx]
        h, lines, e = _draw_core(fig, ax, group, xvar, sxs, sub, vi0 + len(lines_all))
        heat_all += h
        lines_all += lines
        errors += e
    return heat_all, lines_all, errors


def _has_heatmap(members, results) -> bool:
    return any(v.display in FORCED_HEATMAPS or heat_value(v, results)[0] is not None for v in members)


def _is_heat(var, results) -> bool:
    if var.display in FORCED_HEATMAPS:
        return True
    return var.display != "line" and heat_value(var, results)[0] is not None


def _rows_as_lines(var, results: Results, xs, colors):
    """Style "Lines" for ONE 2-D array (the same for all files, or the only file's value):
    one line per row (rows along the X) - as if every row were a file:
    (results, xs, colors) or None."""
    shared = _shared_value(var.name, results)
    if shared is None and len(results) == 1:
        shared = results[0][1].get(var.name)
    if not _is_map(shared):
        return None
    x = next((x for x in xs if not isinstance(x, Exception)), None)
    Z = np.asarray(shared)
    if x is not None and Z.shape[1] != len(x) and Z.shape[0] == len(x):
        Z = Z.T
    n = Z.shape[0]
    per_file = n == len(results) and n > 1  # e.g. fstack(y): row k = file k
    if per_file:
        rows = [(label, {**values, var.name: Z[k]}) for k, (label, values) in enumerate(results)]
        row_colors = list(colors)
    else:
        rows = [(f"{var.name}[{k}]", {var.name: Z[k]}) for k in range(n)]
        if n <= 10:
            row_colors = [f"C{k}" for k in range(n)]
        else:
            import matplotlib.pyplot as _plt  # noqa: F401 - (colormaps)
            cmap = matplotlib.colormaps["viridis"]
            row_colors = [cmap(k / max(1, n - 1)) for k in range(n)]
    return rows, [x] * n, row_colors


def _note_layer(ax, var, before) -> None:
    """Remember the artists a variable just drew (Plot setup -> Layer)."""
    layer = int(getattr(var, "layer", 0) or 0)
    owned = getattr(ax, "_npyviewer_layered", None)
    if owned is None:
        owned = ax._npyviewer_layered = []
    for a in ax.get_children():
        if id(a) not in before:
            owned.append((layer, a, a.get_zorder()))


def _apply_layers(ax) -> None:
    """Plot setup -> Layer: the variables of a subplot drawn in the order of their layers
    (higher on top) - all between the axes' background and the legend; within a layer
    matplotlib's own order (heatmaps below lines below marks)."""
    owned = getattr(ax, "_npyviewer_layered", None)
    if not owned or not any(layer for layer, _, _ in owned):
        return
    levels = sorted({layer for layer, _, _ in owned})
    width = 2.4 / len(levels)  # (below the spines, 2.5)
    for layer, artist, z in owned:
        k = levels.index(layer)
        artist.set_zorder(k * width + min(max(z, 0.0), 4.0) / 4.0 * width * 0.9)


def _make_cell(fig, slot, members, ctx):
    """Axes of one subplot: [(axes, file indices or None, panel title or None)].
    With `split` set on a member: one panel per group, in a small grid inside the
    slot, sharing x (and y, unless switched off) with the first panel."""
    split = next((v.split for v in members if getattr(v, "split", "")), "")
    if not split:
        return [(_new_axes(fig, slot, members), None, None)]
    groups, errors = split_groups(split, ctx.results)
    if not groups:
        ax = _new_axes(fig, slot, members)
        ax.text(0.5, 0.5, "\n".join(list(dict.fromkeys(errors))[:6]) or f"split by {split}: no files",
                transform=ax.transAxes, ha="center", va="center", color="C3", fontsize="small")
        return [(ax, [], None)]
    n = len(groups)
    ncols = int(np.ceil(np.sqrt(n)))
    nrows = int(np.ceil(n / ncols))
    sub = slot.subgridspec(nrows, ncols)
    panels = []
    # a heatmap's y is a position (e.g. each group's own temperatures), not a value to compare
    share_y = ctx.opts.split_share_y and not _has_heatmap(members, ctx.results)
    for k, (title, idx) in enumerate(groups):
        ax = _new_axes(fig, sub[k // ncols, k % ncols], members)
        share_x = getattr(ctx.opts, "split_share_x", False)
        if panels:
            if share_x:
                ax.sharex(panels[0][0])
            if share_y:
                ax.sharey(panels[0][0])
                if k % ncols:
                    ax.tick_params(labelleft=False)
        if k + ncols < n and share_x:  # a panel below with the same x: no x tick labels here
            ax.tick_params(labelbottom=False)
        ax._npyviewer_bottom = k + ncols >= n or not share_x
        ax._npyviewer_panel = True
        ax._npyviewer_inner = bool(k % ncols) and share_y  # y label only at the left
        ax._npyviewer_not_last = (k % ncols != ncols - 1) and k != n - 1 and share_y
        panels.append((ax, idx, title))
    if errors:
        panels[0][0]._npyviewer_split_errors = list(dict.fromkeys(errors))
    return panels


def _panel_ctx(ctx, idx):
    return ctx if idx is None else _subset(ctx, idx)


def _draw_core(fig, ax, members, xvar, xs, ctx, vi0: int = 0):
    results, opts, colors = ctx.results, ctx.opts, ctx.colors
    errors: list[str] = []
    marks = [v for v in members if v.display in MARKS]
    members = [v for v in members if v.display not in MARKS]
    layered = any(getattr(v, "layer", 0) for v in marks + members)

    def children():
        return {id(a) for a in ax.get_children()} if layered else None

    for k, var in enumerate(marks):
        before = children()
        errors += _draw_marks(ax, var, results, colors, vi0 + len(members) + k)
        if layered:
            _note_layer(ax, var, before)
    heat = [v for v in members if _is_heat(v, results)]
    lines = [v for v in members if v not in heat]
    if heat:
        before = children()
        errors += _plot_heatmap(fig, ax, heat[0], results, xvar, opts, layers=getattr(ctx, "layers", False))
        errors += [f"{v.name}: only one heatmap per subplot" for v in heat[1:]]
        if layered:
            _note_layer(ax, heat[0], before)
    for k, var in enumerate(lines):
        before = children()
        errors += _draw_line_variable(ax, var, vi0 + k, lines, results, xs, ctx, vi0)
        if layered:
            _note_layer(ax, var, before)
    if layered:
        _apply_layers(ax)
    return heat, lines, errors


def _draw_line_variable(ax, var, vi, lines, results, xs, ctx, vi0) -> list[str]:
    """One variable as lines: drawn once (the same for all files), one line per file / group,
    or (Style "Lines" of one 2-D array) one line per row."""
    nfiles, opts, style, colors = ctx.nfiles, ctx.opts, ctx.style, ctx.colors
    errors: list[str] = []
    rows = _rows_as_lines(var, results, xs, colors) if var.display == "line" else None
    shared = None if rows is not None else _shared_value(var.name, results)
    if shared is not None:  # e.g. fmean(y): the same for every file -> drawn once
        fi = next((i for i in range(nfiles) if not isinstance(xs[i], Exception)), 0)
        try:
            if isinstance(xs[fi], Exception):
                raise xs[fi]
            which = "(these files)" if getattr(ctx, "is_subset", False) else "(all files)"
            name = _legend_label(var, f"{var.name} {which}", results, {"n": nfiles})
            _plot_lines(ax, name, shared, xs[fi], style, opts, color=f"C{vi % 10}", ls="-",
                        exact=bool(var.label))
        except Exception as e:  # noqa: BLE001
            errors.append(f"{var.name}: {e}")
        return errors
    ctx.per_file_axes.append(ax)
    v_results, v_xs, v_colors = results, xs, colors
    distinct = None
    if rows is not None:  # one line per row of the 2-D array
        v_results, v_xs, v_colors = rows
        nf = len(v_results)
    else:
        nf = nfiles
        distinct = _distinct(var.name, results)
    if distinct is not None:  # e.g. fmean(y, by=T): one value per group -> one line per group
        by = _by_name(var, results)
        v_results = [(_legend_label(var, (f"{var.name}, {by} = {_short(results[i][1].get(by))}" if by else
                                          f"{var.name} group {g + 1}") + f" ({n} file{'s' * (n != 1)})",
                                    [results[i]], {"n": n, "group": g + 1}), results[i][1])
                     for g, (i, n) in enumerate(distinct)]
        v_xs = [xs[i] for i, _ in distinct]
        v_colors = ([f"C{g % 10}" for g in range(len(distinct))] if len(distinct) <= 10
                    else [colors[i] for i, _ in distinct])
    if len(v_results) >= MANY_FILES and _plot_many(ax, var, vi, v_results, v_xs, v_colors, style, opts,
                                                   errors, ctx.cancelled, ctx.layers):
        if var.label and var.label.strip() != "-" and distinct is None:
            _legend_proxies(ax, var, vi, v_results, v_colors, style)
        return errors
    for fi, (label, values) in enumerate(v_results):
        if ctx.cancelled is not None and fi % 200 == 0 and ctx.cancelled():
            raise RenderCancelled()
        try:
            if isinstance(v_xs[fi], Exception):
                raise v_xs[fi]
            if var.label and distinct is None:  # the user's legend text, for this file
                text = _legend_label(var, label, [(label, values)], {"file": label, "n": 1})
                _plot_lines(ax, text, values.get(var.name), v_xs[fi], style, opts,
                            color=(f"C{vi % 10}" if vi0 else None) if nf == 1 else v_colors[fi],
                            ls=None if nf == 1 else LINESTYLES[vi % len(LINESTYLES)], exact=True)
            elif nf == 1:
                _plot_lines(ax, var.name, values.get(var.name), v_xs[fi], style, opts,
                            color=f"C{vi % 10}" if vi0 else None)
            else:
                suffix = f" [{label}]" if (len(lines) > 1 or vi0) and not var.label and rows is None else ""
                _plot_lines(ax, label if not suffix else var.name, values.get(var.name),
                            v_xs[fi], style, opts, color=v_colors[fi],
                            ls=LINESTYLES[vi % len(LINESTYLES)], suffix=suffix, exact=bool(var.label))
        except Exception as e:  # noqa: BLE001
            errors.append(f"{var.name} [{label}]: {e}" if nf > 1 else f"{var.name}: {e}")
    return errors


def _legend_proxies(ax, var, vi, results: Results, colors, style, limit: int = 60) -> None:
    """Legend entries for lines drawn together (one collection): one per distinct text of the
    user's legend template, in the colour of its first file."""
    seen: dict = {}
    for fi, (label, values) in enumerate(results):
        text = _legend_label(var, label, [(label, values)], {"file": label, "n": 1})
        if text not in seen:
            seen[text] = colors[fi] if fi < len(colors) else f"C{vi % 10}"
            if len(seen) > limit:
                return  # (too many for a legend anyway)
    ls = LINESTYLES[vi % len(LINESTYLES)] if style.get("ls") != "none" else "none"
    for text, color in seen.items():
        ax.plot([], [], color=color, ls=ls, marker=style.get("marker"), label=text)


def _legend_label(var, default: str, results: Results, extra: dict) -> str:
    """The legend text of a line: the variable's own (Plot setup -> Legend, a template with
    {variables}) or the automatic one; "-": left out of the legend."""
    template = (getattr(var, "label", "") or "").strip()
    if not template:
        return default
    if template == "-":
        return "_nolegend_"
    names = {"name": var.name, "auto": default, **extra}
    if results and "file" not in names and len(results) == 1:
        names["file"] = results[0][0]
    return overlays.legend_text(template, lambda n, r=results: _overlay_lookup(n, r), names)


def _by_name(var, results: Results) -> str:
    """The by= variable of fmean(..., by=T) & co. (for the automatic group labels), or ""."""
    import re
    m = re.search(r"\bby\s*=\s*([A-Za-z_]\w*)", getattr(var, "expr", "") or "")
    name = m.group(1) if m else ""
    return name if name and results and name in results[0][1] else ""


def _short(value) -> str:
    try:
        a = np.asarray(value)
        if a.size == 1 and a.dtype.kind in "biuf":
            return f"{a.item():g}"
    except Exception:  # noqa: BLE001
        pass
    text = str(value)
    return text if len(text) <= 24 else text[:22] + "…"


def _overlay_lookup(name: str, results: Results):
    """A variable's value for overlay lines (overlays.py) from these files' results."""
    if not results or name not in results[0][1]:
        raise KeyError(name)
    return overlays.overlay_values([values.get(name) for _, values in results])


def _draw_marks(ax, var, results: Results, colors, vi: int) -> list[str]:
    """Style "Vertical / Horizontal lines": a line at each value of the variable (a number or
    numbers per file; the same for all files: drawn once)."""
    vals = [values.get(var.name) for _, values in results]
    bad = [v for v in vals if isinstance(v, Exception)]
    good = [(k, v) for k, v in enumerate(vals) if v is not None and not isinstance(v, Exception)]
    if not good:
        return [f"{var.name}: {_err(bad[0])}" if bad else f"{var.name}: no value"]
    try:
        first = np.asarray(good[0][1])
        same = all(v is good[0][1] or np.array_equal(np.asarray(v), first) for _, v in good[1:])
        pos, cols, seen = [], [], set()
        for k, v in (good[:1] if same else good):
            a = np.asarray(v)
            if a.dtype.kind not in "biuf":
                raise ValueError(f"not a number (dtype {a.dtype})")
            for x in np.ravel(a.astype(float)):
                if np.isfinite(x) and x not in seen:
                    seen.add(x)
                    pos.append(x)
                    cols.append(f"C{vi % 10}" if same or k >= len(colors) else colors[k])
    except ValueError as e:
        return [f"{var.name}: {e}"]
    pos_a = np.asarray(pos, dtype=float)
    keep = np.ones(len(pos_a), bool)
    if not keep.any():
        return [f"{var.name}: no number to draw"]
    if var.display == "vlines":
        ax.vlines(pos_a[keep], 0, 1, transform=ax.get_xaxis_transform(), colors=cols, linewidth=1.0,
                  alpha=0.8, zorder=3, label=_legend_label(var, var.name, results, {"n": len(results)}))
    else:
        ax.hlines(pos_a[keep], 0, 1, transform=ax.get_yaxis_transform(), colors=cols, linewidth=1.0,
                  alpha=0.8, zorder=3, label=_legend_label(var, var.name, results, {"n": len(results)}))
    return [f"{var.name}: {_err(bad[0])} ({len(bad)} file{'s' * (len(bad) != 1)})"] if bad else []


LEGEND_CHOICES = ("auto", "on", "off", "outside")  # Layout -> Legend per subplot


def _finish_axes(ax, heat, lines, errors, opts, logy: bool, extra_handles=(), legend: str = "", members=()):
    """legend: "auto" (the figure's Legend option: when it helps and is not too long), "on",
    "off" or "outside" (right of the plot). Lines with the user's legend text (Plot setup ->
    Legend) are shown in "auto" too."""
    if errors:
        shown = list(dict.fromkeys(errors))
        more = len(shown) - 6
        text = "\n".join(shown[:6]) + (f"\n… and {more} more" if more > 0 else "")
        ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center",
                color="C3", fontsize="small", wrap=True,
                bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"), zorder=10)
    if not heat and len(lines) <= 3:
        ax.set_ylabel(", ".join(v.name for v in lines))
    if opts.grid:
        ax.grid(True, alpha=0.3)
    handles, labels = ax.get_legend_handles_labels()
    for other in extra_handles:  # the second y axis' lines in the same legend
        h, lab = other.get_legend_handles_labels()
        handles, labels = handles + h, labels + lab
    seen = {}
    for h, lab in zip(handles, labels):  # the same text (e.g. "T = 2" for many files): one entry
        if lab not in seen and not lab.startswith("_"):
            seen[lab] = h
    handles, labels = list(seen.values()), list(seen)
    legend = (legend or "auto").strip().lower()
    max_entries = 4 if getattr(ax, "_npyviewer_panel", False) else MAX_LEGEND_ENTRIES  # small split panels
    has_shared = any(lab.endswith(("(all files)", "(these files)")) for lab in labels)
    own = any((getattr(v, "label", "") or "").strip() not in ("", "-") for v in members)
    if legend == "auto":
        show = opts.legend and (1 < len(handles) or has_shared or own) and 0 < len(handles) <= max_entries
    else:
        show = legend in ("on", "outside") and 0 < len(handles) <= 200
    if show:
        ax._npyviewer_user_legend = legend in ("on", "outside")  # (Avoid overlaps leaves it alone)
        # loc="best" tests every data point against every legend position: with large
        # data that alone takes seconds, so use a fixed corner there
        points = sum(len(line.get_xdata()) for line in ax.lines)
        if legend == "outside":
            ax.legend(handles, labels, fontsize="small", loc="upper left", bbox_to_anchor=(1.02, 1.0),
                      borderaxespad=0.0)
        else:
            ax.legend(handles, labels, fontsize="small",
                      loc="best" if points <= LEGEND_BEST_MAX_POINTS else "upper right")
    if logy and not heat:
        ax.set_yscale("log")


def _colorbars(fig, ctx) -> None:
    per_file = list(dict.fromkeys(ctx.per_file_axes))
    cax = getattr(ctx, "cbar_cax", None)  # free layout: a column of its own at the right
    if ctx.color_map is not None and per_file:
        norm, cmap = ctx.color_map
        axes = per_file
        label = ctx.fvar.name if ctx.fvals is not None else "file #"
        if cax is not None:
            fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, label=label)
            cax = None
        else:
            # (lines over a heatmap: beyond the heatmap's own colour bar - _colorbar_beside)
            pad = 0.05
            if any(getattr(a, "_npyviewer_cax", None) is not None for a in axes):
                width = max(a.get_position().width for a in axes) * fig.get_figwidth()  # (inches, roughly)
                pad = min(0.5, 0.55 / max(width, 0.5))
            fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=axes, label=label, shrink=0.9, pad=pad)
    if cax is not None:  # not needed after all
        fig.delaxes(cax)


def render(fig: Figure, variables: list[Variable], results: Results, opts: PlotOptions,
           prepared: dict | None = None, cancelled=None, layers: bool = False) -> None:
    """Draw the figure. prepared: unused (kept for callers).
    cancelled(): optional; when it returns True, RenderCancelled is raised.
    layers: very many lines may become drawing.LinesLayer images that helper
    processes draw (the caller - the figure view - must then keep them updated).
    opts.layout: a free subplot layout (layout.py); otherwise the Row/Col grid."""
    fig.clear()
    ys = [v for v in variables if v.role == "y"]
    if not results:
        fig.text(0.5, 0.5, "No file is included in the figure.\n(Tick a file in the tree.)",
                 ha="center", va="center", color="0.4")
        return
    if not ys:
        fig.text(0.5, 0.5, EMPTY_TEXT, ha="center", va="center", color="0.4")
        return

    nfiles = len(results)
    fvar = next((v for v in variables if v.role == "f"), None)
    fvals, f_error = _file_values(fvar, results)
    colors, color_map = _file_colors(nfiles, opts, fvals)
    ctx = _Ctx(results=results, nfiles=nfiles, opts=opts, style=STYLES[opts.style], fvar=fvar, fvals=fvals,
               colors=colors, color_map=color_map, prepared=prepared, cancelled=cancelled, layers=layers,
               per_file_axes=[])
    notes = [f_error] if f_error else []
    if layout.is_active(getattr(opts, "layout", None)):
        try:
            _render_layout(fig, variables, ys, ctx)
        except layout.LayoutError as e:
            fig.clear()
            fig.text(0.5, 0.5, f"Subplot layout: {e}\n(Figure → Layout…)", ha="center", va="center",
                     color="C3")
            return
    else:
        _render_grid(fig, variables, ys, ctx)
    _colorbars(fig, ctx)
    if notes:
        fig.suptitle("\n".join(notes), color="C3", fontsize="small")
    apply_text_and_spacing(fig, opts)


def _render_grid(fig, variables, ys, ctx) -> None:
    """The Row/Col grid: x shared within a column (or all), one X per column."""
    opts = ctx.opts
    x_by_col = {v.col: v for v in variables if v.role == "x"}
    first_x = next((v for v in variables if v.role == "x"), None)
    rows = sorted({v.row for v in ys})
    cols = sorted({v.col for v in ys})
    gs = fig.add_gridspec(len(rows), len(cols))
    cells = sorted({(v.row, v.col) for v in ys}, key=lambda rc: (rc[1], rc[0]))
    col_axes: dict[int, list] = defaultdict(list)
    first_ax = None
    for r, c in cells:
        if ctx.cancelled is not None and ctx.cancelled():
            raise RenderCancelled()
        members = [v for v in ys if (v.row, v.col) == (r, c)]
        panels = _make_cell(fig, gs[rows.index(r), cols.index(c)], members, ctx)
        ax = panels[0][0]
        if first_ax is None:
            first_ax = ax
        else:
            if opts.share_x_all:
                ax.sharex(first_ax)
            elif col_axes[c]:
                ax.sharex(col_axes[c][0])
            if opts.share_y_all:
                ax.sharey(first_ax)
                if cols.index(c) > 0:
                    ax.tick_params(labelleft=False)
        col_axes[c].append(ax)
        ax._npyviewer_cell = (r, c)
        xvar = x_by_col.get(c, first_x)
        ax._npyviewer_xlabel = xvar.name if xvar is not None else "index"
        ax._npyviewer_panels = panels
        for pax, idx, title in panels:
            sub = _panel_ctx(ctx, idx)
            xs = _x_values(xvar, sub.results)
            heat, lines, errors = _draw_members(fig, pax, members, xvar, xs, sub)
            if pax is ax:
                errors = getattr(ax, "_npyviewer_split_errors", []) + errors
            _finish_axes(pax, heat, lines, errors, opts, opts.logy, members=members)
            if getattr(pax, "_npyviewer_inner", False):
                pax.set_ylabel("")
            if title:
                pax.set_title(title, fontsize="small")
    for c, axes in col_axes.items():
        for ax in axes:
            last = ax is axes[-1]
            for pax, _, _ in ax._npyviewer_panels:
                bottom = getattr(pax, "_npyviewer_bottom", True)
                shared_with_column = pax is ax or getattr(opts, "split_share_x", False)
                if not bottom or (not last and shared_with_column):
                    pax.tick_params(labelbottom=False)
                else:
                    pax.set_xlabel(ax._npyviewer_xlabel)
                if opts.logx:
                    pax.set_xscale("log")


def _render_layout(fig, variables, ys, ctx) -> None:
    """A free layout (layout.py): subplots by name, with their own settings, a second
    y axis, sharing groups, and blocks of subplots repeated for every group of files."""
    opts = ctx.opts
    spec = opts.layout
    props = spec.get("subplots", {}) or {}
    names = layout.names(spec)
    reps = layout.repeats(spec)
    groups, rep_errors = {}, []
    for block, r in reps.items():
        groups[block], errs = split_groups(r["by"], ctx.results)
        what = "the layout" if block == layout.ALL else block
        rep_errors += [f"{what} repeated per {r['by']}: {e}" for e in errs]
    counts = {b: (len(groups[b]), r["arrange"], r["ncols"]) for b, r in reps.items()}
    block_titles = {b: str(t) for b, t in (spec.get("titles") or {}).items() if str(t or "").strip()}
    titled = {b for b in block_titles if b != layout.ALL or layout.ALL in reps}
    inst = layout.instances(fig, spec, counts, colorbar=ctx.color_map is not None or ctx.fvals is not None,
                            titled=titled)
    title_slots = {key[1]: inst.pop(key) for key in [k for k in inst if isinstance(k, tuple)]}
    if None in inst:
        ctx.cbar_cax = fig.add_subplot(inst.pop(None))
    default = names[0]
    where = {v.name: (v.cell if getattr(v, "cell", "") in names else default) for v in ys}
    xvars = [v for v in variables if v.role == "x"]
    first_x = xvars[0] if xvars else None
    cells = []  # (name, instance, panels, context, label): all axes first, then sharing, then drawing
    for name in names:
        members = [v for v in ys if where[v.name] == name]
        if not members:
            continue  # a subplot nothing is put into: its space stays empty
        for slot, ins, top in inst.get(name, []):
            c, label = ctx, None
            if ins is not None:
                title, idx = groups[ins[0]][ins[1]]
                c = _subset(ctx, idx)
                label = title if top and ins[0] not in titled else None  # (a titled copy: in its title)
            panels = _make_cell(fig, slot, members, c)
            if ins is not None:
                for pax, _, _ in panels:
                    pax._npyviewer_panel = True  # small: legends only with few entries
            cells.append((name, ins, panels, c, label))
    labelled = {ins for _, ins, _, _, label in cells if label}
    for k, (name, ins, panels, c, label) in enumerate(cells):  # a copy whose top subplots are empty
        if ins is not None and ins not in labelled and ins[0] not in titled:
            cells[k] = (name, ins, panels, c, groups[ins[0]][ins[1]][0])
            labelled.add(ins)
    if not cells:
        raise layout.LayoutError("nothing to draw" + (f" ({rep_errors[0]})" if rep_errors else ""))
    if rep_errors:
        first = cells[0][2][0][0]
        first._npyviewer_split_errors = getattr(first, "_npyviewer_split_errors", []) + rep_errors
    ctx.all_axes = [pax for _, _, panels, _, _ in cells for pax, _, _ in panels]
    heat_cells = {name for name in names if _has_heatmap([v for v in ys if where[v.name] == name], ctx.results)}
    for key in ("sharex", "sharey"):
        share: dict = {}
        for name, ins, panels, _, _ in cells:
            group = str(props.get(name, {}).get(key, "") or "").strip()
            if group:  # within one copy of a repeated block
                share.setdefault((group, ins), []).append(panels[0][0])
            elif ins is not None and key == "sharey" and opts.split_share_y and name not in heat_cells:
                share.setdefault(("__copies", name), []).append(panels[0][0])  # the same subplot in every copy
            elif ins is not None and key == "sharex" and opts.split_share_x:
                share.setdefault(("__copies", name), []).append(panels[0][0])
        if (opts.share_x_all and key == "sharex") or (opts.share_y_all and key == "sharey"):
            share = {"all": [panels[0][0] for _, _, panels, _, _ in cells]}
        for members_ax in share.values():
            for ax in members_ax[1:]:
                (ax.sharex if key == "sharex" else ax.sharey)(members_ax[0])

    def cells_of(v):
        return [c.strip() for c in str(getattr(v, "cell", "") or "").split(",") if c.strip()]
    for name, ins, panels, c, label in cells:
        if ctx.cancelled is not None and ctx.cancelled():
            raise RenderCancelled()
        p = props.get(name, {}) or {}
        members = [v for v in ys if where[v.name] == name]
        left = [v for v in members if getattr(v, "axis", "left") != "right"]
        right = [v for v in members if getattr(v, "axis", "left") == "right" and v.display not in HEATMAPS]
        xvar = next((v for v in xvars if name in cells_of(v)), None) or next(
            (v for v in xvars if not any(cc in names for cc in cells_of(v))), None) or first_x
        twin_y = None  # split panels share the second y axis too
        for pax, idx, title in panels:
            sub = _panel_ctx(c, idx)
            xs = _x_values(xvar, sub.results)
            _draw_layout_panel(fig, pax, name, p, members, left, right, xvar, xs, sub, opts,
                               title, pax is panels[0][0], twin_y, len(panels) > 1,
                               label=label if pax is panels[0][0] or len(panels) == 1 else None)
            if right and twin_y is None and opts.split_share_y:
                twin_y = getattr(pax, "_npyviewer_twin", None)
    # titles of whole blocks (Layout -> title of a block / of the whole layout): templates with
    # {variables} of the block's files, {group} = the copy's group, {n} = its number of files
    for block, template in block_titles.items():
        if block == layout.ALL and block not in titled:
            fig.suptitle(_block_title(template, ctx.results, {"n": len(ctx.results)}), fontsize="large")
            continue
        for sub, ins in title_slots.get(block, []):
            res, extra = ctx.results, {"n": len(ctx.results)}
            if ins is not None and ins[0] in groups:
                gtitle, idx = groups[ins[0]][ins[1]]
                res = [ctx.results[i] for i in idx]
                extra = {"group": gtitle, "n": len(idx)}
            sub.suptitle(_block_title(template, res, extra), fontsize="medium")


def _block_title(template: str, results: Results, extra: dict) -> str:
    return overlays.legend_text(template, lambda n, r=results: _overlay_lookup(n, r), extra)


def _draw_layout_panel(fig, ax, name, p, members, left, right, xvar, xs, ctx, opts, title, first, twin_y,
                       split, label=None):
    if not members:
        ax.text(0.5, 0.5, f"{name}\n(no variable)", transform=ax.transAxes, ha="center", va="center",
                color="0.6")
    heat, lines, errors = _draw_members(fig, ax, left, xvar, xs, ctx)
    if first:
        errors = getattr(ax, "_npyviewer_split_errors", []) + errors
    twins = []
    if right:
        ax2 = ax.twinx()
        if twin_y is not None:
            ax2.sharey(twin_y)
        ax._npyviewer_twin = ax2
        h2, l2, e2 = _draw_members(fig, ax2, right, xvar, xs, ctx, vi0=len(lines) or 1)
        errors += e2
        twins.append(ax2)
        ax2.set_ylabel(p.get("ylabel_right") or ", ".join(v.name for v in l2))
        if p.get("logy_right"):
            ax2.set_yscale("log")
        ymin, ymax = layout.number(p.get("ymin_right")), layout.number(p.get("ymax_right"))
        if ymin is not None or ymax is not None:
            ax2.set_ylim(ymin, ymax)
    if str(p.get("lines", "") or "").strip():  # Lines over the subplot (overlays.py)
        errors += overlays.draw_overlays(ax, p["lines"], lambda n, r=ctx.results: _overlay_lookup(n, r))
    _finish_axes(ax, heat, lines, errors, opts, opts.logy or bool(p.get("logy")), extra_handles=twins,
                 legend=str(p.get("legend", "") or ""), members=members)
    if getattr(ax, "_npyviewer_inner", False):
        ax.set_ylabel("")
    if twins and getattr(ax, "_npyviewer_not_last", False):
        twins[0].set_ylabel("")
        twins[0].tick_params(labelright=False)
    if getattr(ax, "_npyviewer_bottom", True):
        ax.set_xlabel(p.get("xlabel") or (xvar.name if xvar is not None else "index"))
    if p.get("ylabel") and not getattr(ax, "_npyviewer_inner", False):
        ax.set_ylabel(p["ylabel"])
    parts = [label, p.get("title"), title if split else None]
    if any(parts):
        ax.set_title(": ".join(filter(None, parts)), fontsize="small" if (split or label) else "medium",
                     fontweight="bold" if label and not p.get("title") and not split else None)
    if opts.logx or p.get("logx"):
        ax.set_xscale("log")
    xmin, xmax = layout.number(p.get("xmin")), layout.number(p.get("xmax"))
    if xmin is not None or xmax is not None:
        ax.set_xlim(xmin, xmax)
    ymin, ymax = layout.number(p.get("ymin")), layout.number(p.get("ymax"))
    if ymin is not None or ymax is not None:
        ax.set_ylim(ymin, ymax)
    if p.get("equal"):
        ax.set_aspect("equal", adjustable="datalim")
    for axis_name in ("x", "y"):  # tick settings of this subplot (textfit leaves them alone)
        n = layout.number(p.get(f"{axis_name}ticks"))
        if n is not None and n >= 1:
            from matplotlib.ticker import MaxNLocator
            (ax.xaxis if axis_name == "x" else ax.yaxis).set_major_locator(MaxNLocator(nbins=max(1, int(n) - 1)))
            setattr(ax, f"_npyviewer_user_{axis_name}ticks", True)
    rot = layout.number(p.get("xrot"))
    if rot is not None:
        ax.tick_params(axis="x", labelrotation=rot)
        if rot % 180:
            for lab in ax.get_xticklabels():
                lab.set_ha("right")
        ax._npyviewer_user_xticks = True
    ax._npyviewer_name = name
