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
from .plotspec import HEATMAPS, AGGREGATES, Variable

STYLES = {
    "Lines": dict(ls="-"),
    "Markers": dict(ls="none", marker=".", ms=4),
    "Lines + markers": dict(ls="-", marker=".", ms=4),
}
LINESTYLES = ["-", "--", ":", "-."]
COMPLEX_MODES = ["Re & Im", "Abs", "Phase", "Re", "Im"]
FILE_COLOR_MODES = ["Auto", "Cycle", "Colormap"]
HEAT_ROW_MODES = ["Fill gaps", "Equal height"]
AGG_GRID_MODES = {  # label -> heatmap_core.aggregate(grid=...); "per_grid" groups first
    "x of first file": "first", "each x grid separately": "per_grid",
    "common x (full range)": "union", "common x (overlap)": "overlap", "x bins": "bins",
}
HEAT_DUPLICATE_MODES = {  # label -> heatmap_core.heatmap(duplicates=...)
    "Split row": "split", "Average": "mean", "Median": "median",
    "First file": "first", "Last file": "last",
}
FAVOURITE_CMAPS = ["viridis", "plasma", "inferno", "magma", "cividis", "turbo",
                   "RdBu_r", "coolwarm", "seismic", "twilight", "gray"]
MAX_LEGEND_ENTRIES = 12
LEGEND_BEST_MAX_POINTS = 20_000  # above this, legends go to a fixed corner (placing them is slow)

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
    agg_grid: str = "x of first file"  # how aggregates combine files with different x
    layout: dict = field(default_factory=dict)  # free subplot layout (layout.py); empty: Row/Col grid
    split_share_y: bool = True  # panels of a split subplot (Variable.split) share their y range
    split_share_x: bool = False  # ... and their x range (off: e.g. spectra around different frequencies)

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
def _plot_lines(ax, name, value, x, style, opts, color=None, ls=None, suffix=""):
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
        labels = [f"{name}[{j}]{suffix}" for j in range(y.shape[1])]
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
            line = add_line(ax, xs, col.real, label=f"Re {lab}", **kw)
            dashed = {**kw, "color": line.get_color(), "alpha": 0.6}
            if dashed.get("ls") != "none":
                dashed["ls"] = "--"
            add_line(ax, xs, col.imag, label=f"Im {lab}", **dashed)
        else:
            f = {"Abs": np.abs, "Phase": np.angle, "Re": np.real, "Im": np.imag}[mode]
            prefix = {"Abs": "|·| ", "Phase": "arg ", "Re": "Re ", "Im": "Im "}[mode]
            add_line(ax, xs, f(col), label=prefix + lab, **kw)


# ------------------------------------------------------- aggregate over files ---
AGGREGATE_LABELS = {"mean": "mean", "mean_std": "mean \u00b1 std", "median": "median",
                    "minmax": "mean, min\u2013max", "sum": "sum", "mean_by_f": "mean"}


def _value_norm(fvals):
    lo, hi = min(fvals), max(fvals)
    return Normalize(lo, hi if hi > lo else lo + 1)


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


def aggregate_key(var: Variable, xvar: Variable | None, fvar: Variable | None, opts: PlotOptions) -> tuple:
    """Identifies an aggregate within one set of results (for prepared curves)."""
    return (var.name, var.display, xvar.name if xvar is not None else None,
            fvar.name if fvar is not None and var.display == "mean_by_f" else None,
            AGG_GRID_MODES.get(opts.agg_grid, "first"), opts.complex_mode)


def aggregate_requests(variables: list[Variable]) -> list[tuple]:
    """(Y variable, its X variable, file-value variable) for every aggregate in the figure."""
    fvar = next((v for v in variables if v.role == "f"), None)
    return [(v, column_x(variables, v.col), fvar) for v in variables
            if v.role == "y" and v.display in AGGREGATES]


def compute_aggregate(var, results, xs, fvals, fvar, opts, accumulate_fn=None) -> tuple[list[dict], list[str]]:
    """The curves of an aggregate (numbers only, no drawing) and error messages.

    Every curve: dict(x, y, low, high, n (files), grid (number or None), value (file value or None)).
    accumulate_fn: e.g. a parallel replacement for heatmap_core.accumulate.
    """
    errors, rows, xrows, used = [], [], [], []
    for fi, (label, values) in enumerate(results):
        try:
            if isinstance(xs[fi], Exception):
                raise xs[fi]
            y = _numeric(values.get(var.name), opts.complex_mode, for_image=True)
            if y.ndim != 1:
                raise ValueError(f"shape {y.shape}: only 1-D data can be aggregated over files")
            x = xs[fi] if xs[fi] is not None else np.arange(y.size)
            if len(x) != y.size:
                raise ValueError(f"length {y.size} does not match X length {len(x)}")
            rows.append(y)
            xrows.append(x)
            used.append(fi)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{var.name} [{label}]: {e}")
    if not rows:
        return [], errors or [f"{var.name}: no data"]
    grid = AGG_GRID_MODES.get(opts.agg_grid, "first")

    def curves(members, how, value=None):
        groups = (heatmap_core.group_by_grid([xrows[k] for k in members]) if grid == "per_grid"
                  else [list(range(len(members)))])
        out = []
        for g, idx in enumerate(groups):
            sel = [members[i] for i in idx]
            try:
                x, y, low, high = heatmap_core.aggregate([xrows[k] for k in sel], [rows[k] for k in sel], how,
                                                         "first" if grid == "per_grid" else grid,
                                                         accumulate_fn=accumulate_fn)
            except ValueError as e:
                errors.append(f"{var.name}: {e}")
                continue
            out.append(dict(x=x, y=y, low=low, high=high, n=len(sel),
                            grid=g + 1 if len(groups) > 1 else None, value=value))
        return out

    if var.display == "mean_by_f":
        if fvals is None:
            return [], errors + [f"{var.name}: 'Mean per file value' needs a File value variable"]
        groups: dict[float, list[int]] = {}
        for k, fi in enumerate(used):
            groups.setdefault(fvals[fi], []).append(k)
        return [c for value in sorted(groups) for c in curves(groups[value], "mean", value)], errors
    return curves(list(range(len(rows))), var.display), errors


def _plot_aggregate(ax, var, vi, curves, fvals, fvar, opts, style) -> None:
    """Draw the curves of compute_aggregate()."""
    kw = {k: v for k, v in style.items() if k != "ls"}
    ls = style.get("ls", "-")
    if ls != "none":
        ls = LINESTYLES[vi % len(LINESTYLES)] if vi else "-"
    what = AGGREGATE_LABELS[var.display]
    if var.display == "mean_by_f":
        norm, cmap = _value_norm(fvals), opts.colormap()
        for c in curves:
            add_line(ax, c["x"], c["y"], color=cmap(norm(c["value"])), ls=ls, **kw,
                     label=f"{var.name}, {fvar.name} = {c['value']:.4g} ({c['n']})"
                           + (f", x grid {c['grid']}" if c["grid"] else ""))
        return
    for c in curves:
        color = f"C{(c['grid'] - 1) % 10}" if c["grid"] else f"C{vi % 10}"
        line = add_line(ax, c["x"], c["y"], color=color, ls=ls, **kw,
                        label=f"{var.name} ({what} of {c['n']} file{'s' * (c['n'] != 1)}"
                              + (f", x grid {c['grid']}" if c["grid"] else "") + ")")
        if c["low"] is not None:
            bx, blow, bhigh = _reduced_band(c["x"], c["low"], c["high"])
            ax.fill_between(bx, blow, bhigh, color=line.get_color(), alpha=0.25, linewidth=0)


def _reduced_band(x, low, high):
    """A band (fill_between) with at most ~2*BINS points: per bin the lowest low and highest high."""
    xm = _monotonic_x(x)
    if xm is None or len(xm) <= MIN_POINTS:
        return x, low, high
    xr, lo = reduce_rows(xm, np.asarray(low, dtype=float))
    _, hi = reduce_rows(xm, np.asarray(high, dtype=float))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lo2 = np.fmin(lo[0::2], lo[1::2])
        hi2 = np.fmax(hi[0::2], hi[1::2])
    return np.repeat((xr[0::2] + xr[1::2]) / 2, 1), lo2, hi2


# ----------------------------------------------------------------- heatmap ---
def _plot_heatmap(fig, ax, var, results, xs, fvar, opts) -> list[str]:
    shared = _shared_value(var.name, results)
    if shared is not None:  # e.g. fstack(y): one 2-D array for all files - drawn as it is
        k = next((i for i, x in enumerate(xs) if not isinstance(x, Exception)), 0)
        results, xs = [("all files", results[k][1])], [xs[k]]
    else:
        distinct = _distinct(var.name, results)
        if distinct is not None:  # groups (fmean(..., by=...)): one row per group
            results = [results[k] for k, _ in distinct]
            xs = [xs[k] for k, _ in distinct]
    errors, rows, per_file = [], [], defaultdict(int)
    for fi, (label, values) in enumerate(results):
        try:
            if isinstance(xs[fi], Exception):
                raise xs[fi]
            x = xs[fi]
            y = _numeric(values.get(var.name), opts.complex_mode, for_image=True)
            if y.ndim == 1:
                file_rows = [y]
            elif y.ndim == 2:
                if x is not None and y.shape[1] != len(x) and y.shape[0] == len(x):
                    y = y.T
                file_rows = list(y)
            else:
                raise ValueError(f"shape {y.shape}: need 1-D (one row per file) or 2-D")
            for r in file_rows:
                xr = x if x is not None else np.arange(r.size)
                if len(xr) != r.size:
                    raise ValueError(f"length {r.size} does not match X length {len(xr)}")
                rows.append((fi, np.asarray(xr, dtype=float), r.astype(float)))
                per_file[fi] += 1
        except Exception as e:  # noqa: BLE001
            errors.append(f"{var.name} [{label}]: {e}" if len(results) > 1 else f"{var.name}: {e}")
    if not rows:
        return errors or [f"{var.name}: no data"]

    # ---- y axis: a value per file (real positions), file names or file numbers
    one_per_file = all(n == 1 for n in per_file.values())
    source = var.heat_y or (fvar.name if fvar is not None else ":name")
    centers, value_axis = None, False
    if not source.startswith(":"):
        if not one_per_file:
            errors.append(f"{var.name}: y axis '{source}' needs exactly one row per file "
                          "(some files give 2-D data) - using row numbers")
        else:
            vals, err = _scalar_per_file(source, results)
            if err:
                errors.append(f"heatmap y axis {err} - using file names")
                source = ":name"
            else:
                centers = np.array([vals[fi] for fi, _, _ in rows])
                value_axis = True
                ylabel = source
    if centers is None:
        centers = np.arange(len(rows), dtype=float)
        ylabel = ("file #" if source == ":index" else "file") if one_per_file else "row"

    log = opts.logy and value_axis and bool(np.all(centers > 0))
    equal = opts.heat_rows == "Equal height" and value_axis
    duplicates = HEAT_DUPLICATE_MODES.get(opts.heat_duplicates, "split")

    cmap = opts.colormap()
    vmin, vmax = _limits(np.concatenate([r for _, _, r in rows]), opts.robust, opts.log_color)
    norm = LogNorm(vmin, vmax) if opts.log_color else Normalize(vmin, vmax)
    mesh = heatmap_core.heatmap(ax, [x for _, x, _ in rows], [r for _, _, r in rows], centers,
                                equal_height=equal, log=log, duplicates=duplicates,
                                cmap=cmap, norm=norm)
    proj = getattr(ax, "_npyviewer_proj", None)
    if proj is not None and var.display == "heatmap_proj":
        errors += _plot_projections(proj, var, rows, centers, opts)
        fig.colorbar(mesh, ax=[ax, proj[1]], label=var.name)
    else:
        cax = getattr(ax, "_npyviewer_cax", None)
        if cax is not None:  # its own slot next to the heatmap (works in nested layouts)
            fig.colorbar(mesh, cax=cax, label=var.name)
        else:
            fig.colorbar(mesh, ax=ax, label=var.name)
    ax.set_ylabel(ylabel)
    if ylabel == "file" and len(rows) <= 30:
        ax.set_yticks(centers, [results[fi][0] for fi, _, _ in rows], fontsize="x-small")
    return errors


def _plot_projections(proj, var, rows, centers, opts) -> list[str]:
    """Above the heatmap: the mean over its rows along x; to its right: the mean of
    every row (at the row's y position)."""
    top, right = proj
    try:
        x0 = rows[0][1]
        if all(x is x0 or (x.shape == x0.shape and np.array_equal(x, x0)) for _, x, _ in rows):
            stack = heatmap_core.stack_rows([r for _, _, r in rows])
        else:  # different x grids: on the first one
            stack = np.vstack([heatmap_core.resample(x0, x, r) for _, x, r in rows])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            along_x = np.nanmean(stack, axis=0)
            per_row = np.nanmean(stack, axis=1)
        add_line(top, x0, along_x, color="C0", lw=1.2)
        order = np.argsort(centers, kind="stable")
        right.plot(per_row[order], np.asarray(centers)[order], color="C0", lw=1.2, marker="." if len(order) < 60 else "")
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
        ax = fig.add_subplot(sub[1, 0])
        top = fig.add_subplot(sub[0, 0], sharex=ax)
        right = fig.add_subplot(sub[1, 1], sharey=ax)
        top.tick_params(labelbottom=False)
        right.tick_params(labelleft=False)
        ax._npyviewer_proj = (top, right)
        return ax
    if any(v.display == "heatmap" for v in members) and isinstance(slot.get_gridspec(), GridSpecFromSubplotSpec):
        # nested slot: colour bar in a slot of its own (matplotlib misplaces fig.colorbar(ax=...) there)
        sub = slot.subgridspec(1, 2, width_ratios=[20, 1], wspace=0.02)
        ax = fig.add_subplot(sub[0, 0])
        ax._npyviewer_cax = fig.add_subplot(sub[0, 1])
        return ax
    return fig.add_subplot(slot)


def _subset(ctx, idx: list[int]):
    """The context for some of the files only (split panels, Variable.only)."""
    sub = _Ctx(**ctx.__dict__)
    sub.results = [ctx.results[i] for i in idx]
    sub.nfiles = len(idx)
    sub.colors = [ctx.colors[i] for i in idx]
    sub.fvals = [ctx.fvals[i] for i in idx] if ctx.fvals is not None else None
    sub.prepared = None  # prepared aggregates are over all files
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
    variable `name` (sorted by value), and errors."""
    from . import fileagg
    keys, values, errors = [], [], []
    for k, (label, vals) in enumerate(results):
        v = vals.get(name, KeyError(f"no variable {name!r}"))
        if isinstance(v, Exception):
            errors.append(f"split by {name}: {v}")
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
    for k, (title, idx) in enumerate(groups):
        ax = _new_axes(fig, sub[k // ncols, k % ncols], members)
        share_x = getattr(ctx.opts, "split_share_x", False)
        if panels:
            if share_x:
                ax.sharex(panels[0][0])
            if ctx.opts.split_share_y:
                ax.sharey(panels[0][0])
                if k % ncols:
                    ax.tick_params(labelleft=False)
        if k + ncols < n and share_x:  # a panel below with the same x: no x tick labels here
            ax.tick_params(labelbottom=False)
        ax._npyviewer_bottom = k + ncols >= n or not share_x
        ax._npyviewer_panel = True
        ax._npyviewer_inner = bool(k % ncols) and ctx.opts.split_share_y  # y label only at the left
        ax._npyviewer_not_last = (k % ncols != ncols - 1) and k != n - 1 and ctx.opts.split_share_y
        panels.append((ax, idx, title))
    if errors:
        panels[0][0]._npyviewer_split_errors = list(dict.fromkeys(errors))
    return panels


def _panel_ctx(ctx, idx):
    return ctx if idx is None else _subset(ctx, idx)


def _draw_core(fig, ax, members, xvar, xs, ctx, vi0: int = 0):
    results, nfiles, opts, style = ctx.results, ctx.nfiles, ctx.opts, ctx.style
    fvar, fvals, colors = ctx.fvar, ctx.fvals, ctx.colors
    errors: list[str] = []
    heat = [v for v in members if v.display in HEATMAPS]
    lines = [v for v in members if v.display not in HEATMAPS]  # per file or aggregated
    if heat:
        errors += _plot_heatmap(fig, ax, heat[0], results, xs, fvar, opts)
        errors += [f"{v.name}: only one heatmap per subplot" for v in heat[1:]]
    for k, var in enumerate(lines):
        vi = vi0 + k
        if var.display in AGGREGATES:
            key = aggregate_key(var, xvar, fvar, opts)
            if ctx.prepared is not None and key in ctx.prepared:
                curves, agg_errors = ctx.prepared[key]
            else:
                curves, agg_errors = compute_aggregate(var, results, xs, fvals, fvar, opts)
            errors += agg_errors
            if curves:
                _plot_aggregate(ax, var, vi, curves, fvals, fvar, opts, style)
            if var.display == "mean_by_f" and fvals is not None:
                ctx.value_axes.append(ax)
            continue
        shared = _shared_value(var.name, results)
        if shared is not None:  # e.g. fmean(y): the same for every file -> drawn once
            fi = next((i for i in range(nfiles) if not isinstance(xs[i], Exception)), 0)
            try:
                if isinstance(xs[fi], Exception):
                    raise xs[fi]
                _plot_lines(ax, f"{var.name} (all files)", shared, xs[fi], style, opts,
                            color=f"C{vi % 10}", ls="-")
            except Exception as e:  # noqa: BLE001
                errors.append(f"{var.name}: {e}")
            continue
        ctx.per_file_axes.append(ax)
        v_results, v_xs, v_colors = results, xs, colors
        distinct = _distinct(var.name, results)
        if distinct is not None:  # e.g. fmean(y, by=T): one value per group -> one line per group
            v_results = [(f"{var.name} group {g + 1} ({n} file{'s' * (n != 1)})", results[i][1])
                         for g, (i, n) in enumerate(distinct)]
            v_xs = [xs[i] for i, _ in distinct]
            v_colors = ([f"C{g % 10}" for g in range(len(distinct))] if len(distinct) <= 10
                        else [colors[i] for i, _ in distinct])
        if len(v_results) >= MANY_FILES and _plot_many(ax, var, vi, v_results, v_xs, v_colors, style, opts,
                                                       errors, ctx.cancelled, ctx.layers):
            continue
        for fi, (label, values) in enumerate(v_results):
            if ctx.cancelled is not None and fi % 200 == 0 and ctx.cancelled():
                raise RenderCancelled()
            try:
                if isinstance(v_xs[fi], Exception):
                    raise v_xs[fi]
                if nfiles == 1:
                    _plot_lines(ax, var.name, values.get(var.name), v_xs[fi], style, opts,
                                color=f"C{vi % 10}" if vi0 else None)
                else:
                    suffix = f" [{label}]" if len(lines) > 1 or vi0 else ""
                    _plot_lines(ax, label if not suffix else var.name, values.get(var.name),
                                v_xs[fi], style, opts, color=v_colors[fi],
                                ls=LINESTYLES[vi % len(LINESTYLES)], suffix=suffix)
            except Exception as e:  # noqa: BLE001
                errors.append(f"{var.name} [{label}]: {e}" if nfiles > 1 else f"{var.name}: {e}")
    return heat, lines, errors


def _finish_axes(ax, heat, lines, errors, opts, logy: bool, extra_handles=()):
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
    has_aggregate = any(v.display in AGGREGATES for v in lines)
    max_entries = 4 if getattr(ax, "_npyviewer_panel", False) else MAX_LEGEND_ENTRIES  # small split panels
    if opts.legend and (1 < len(handles) or has_aggregate) and 0 < len(handles) <= max_entries:
        # loc="best" tests every data point against every legend position: with large
        # data that alone takes seconds, so use a fixed corner there
        points = sum(len(line.get_xdata()) for line in ax.lines)
        ax.legend(handles, labels, fontsize="small",
                  loc="best" if points <= LEGEND_BEST_MAX_POINTS else "upper right")
    if logy and not heat:
        ax.set_yscale("log")


def _colorbars(fig, ctx) -> None:
    per_file = list(dict.fromkeys(ctx.per_file_axes))
    cax = getattr(ctx, "cbar_cax", None)  # free layout: a column of its own at the right
    if ctx.color_map is not None and per_file:
        norm, cmap = ctx.color_map
        axes = per_file + [a for a in ctx.value_axes if a not in per_file] if ctx.fvals is not None else per_file
        label = ctx.fvar.name if ctx.fvals is not None else "file #"
        if cax is not None:
            fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, label=label)
            cax = None
        else:
            fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=axes, label=label, shrink=0.9)
    elif ctx.value_axes:
        sm = ScalarMappable(norm=_value_norm(ctx.fvals), cmap=ctx.opts.colormap())
        if cax is not None:
            fig.colorbar(sm, cax=cax, label=ctx.fvar.name)
            cax = None
        else:
            fig.colorbar(sm, ax=ctx.value_axes, label=ctx.fvar.name, shrink=0.9)
    if cax is not None:  # not needed after all
        fig.delaxes(cax)


def render(fig: Figure, variables: list[Variable], results: Results, opts: PlotOptions,
           prepared: dict | None = None, cancelled=None, layers: bool = False) -> None:
    """Draw the figure. prepared: {aggregate_key: (curves, errors)} computed beforehand
    (e.g. in the background); aggregates missing there are computed here.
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
               value_axes=[], per_file_axes=[])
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
            _finish_axes(pax, heat, lines, errors, opts, opts.logy)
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
        rep_errors += [f"{block} repeated per {r['by']}: {e}" for e in errs]
    counts = {b: (len(groups[b]), r["arrange"], r["ncols"]) for b, r in reps.items()}
    inst = layout.instances(fig, spec, counts, colorbar=ctx.color_map is not None or ctx.fvals is not None)
    if None in inst:
        ctx.cbar_cax = fig.add_subplot(inst.pop(None))
    default = names[0]
    where = {v.name: (v.cell if getattr(v, "cell", "") in names else default) for v in ys}
    xvars = [v for v in variables if v.role == "x"]
    first_x = xvars[0] if xvars else None
    cells = []  # (name, instance, panels, context, label): all axes first, then sharing, then drawing
    for name in names:
        members = [v for v in ys if where[v.name] == name]
        for slot, ins, top in inst.get(name, []):
            c, label = ctx, None
            if ins is not None:
                title, idx = groups[ins[0]][ins[1]]
                c = _subset(ctx, idx)
                label = title if top else None
            panels = _make_cell(fig, slot, members, c)
            if ins is not None:
                for pax, _, _ in panels:
                    pax._npyviewer_panel = True  # small: legends only with few entries
            cells.append((name, ins, panels, c, label))
    if not cells:
        raise layout.LayoutError("nothing to draw" + (f" ({rep_errors[0]})" if rep_errors else ""))
    if rep_errors:
        first = cells[0][2][0][0]
        first._npyviewer_split_errors = getattr(first, "_npyviewer_split_errors", []) + rep_errors
    ctx.all_axes = [pax for _, _, panels, _, _ in cells for pax, _, _ in panels]
    for key in ("sharex", "sharey"):
        share: dict = {}
        for name, ins, panels, _, _ in cells:
            group = str(props.get(name, {}).get(key, "") or "").strip()
            if group:  # within one copy of a repeated block
                share.setdefault((group, ins), []).append(panels[0][0])
            elif ins is not None and key == "sharey" and opts.split_share_y:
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
    _finish_axes(ax, heat, lines, errors, opts, opts.logy or bool(p.get("logy")), extra_handles=twins)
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
