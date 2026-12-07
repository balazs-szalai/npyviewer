"""Drawing the custom figure with matplotlib (no Qt in here).

Input: the plot variables and, for every included file, a dict of evaluated
values ``{variable name: value or Exception}``.
"""

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import matplotlib
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LogNorm, Normalize
from matplotlib.figure import Figure

from . import heatmap_core
from .plotspec import AGGREGATES, Variable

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
    return [cmap(norm(v)) for v in values], (norm, cmap)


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
            ax.plot(xs, col, label=lab, **kw)
        elif mode == "Re & Im":
            line, = ax.plot(xs, col.real, label=f"Re {lab}", **kw)
            dashed = {**kw, "color": line.get_color(), "alpha": 0.6}
            if dashed.get("ls") != "none":
                dashed["ls"] = "--"
            ax.plot(xs, col.imag, label=f"Im {lab}", **dashed)
        else:
            f = {"Abs": np.abs, "Phase": np.angle, "Re": np.real, "Im": np.imag}[mode]
            prefix = {"Abs": "|·| ", "Phase": "arg ", "Re": "Re ", "Im": "Im "}[mode]
            ax.plot(xs, f(col), label=prefix + lab, **kw)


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
            ax.plot(c["x"], c["y"], color=cmap(norm(c["value"])), ls=ls, **kw,
                    label=f"{var.name}, {fvar.name} = {c['value']:.4g} ({c['n']})"
                          + (f", x grid {c['grid']}" if c["grid"] else ""))
        return
    for c in curves:
        color = f"C{(c['grid'] - 1) % 10}" if c["grid"] else f"C{vi % 10}"
        line, = ax.plot(c["x"], c["y"], color=color, ls=ls, **kw,
                        label=f"{var.name} ({what} of {c['n']} file{'s' * (c['n'] != 1)}"
                              + (f", x grid {c['grid']}" if c["grid"] else "") + ")")
        if c["low"] is not None:
            ax.fill_between(c["x"], c["low"], c["high"], color=line.get_color(), alpha=0.25, linewidth=0)


# ----------------------------------------------------------------- heatmap ---
def _plot_heatmap(fig, ax, var, results, xs, fvar, opts) -> list[str]:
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
    fig.colorbar(mesh, ax=ax, label=var.name)
    ax.set_ylabel(ylabel)
    if ylabel == "file" and len(rows) <= 30:
        ax.set_yticks(centers, [results[fi][0] for fi, _, _ in rows], fontsize="x-small")
    return errors


# ------------------------------------------------------------------ figure ---
def render(fig: Figure, variables: list[Variable], results: Results, opts: PlotOptions,
           prepared: dict | None = None) -> None:
    """Draw the figure. prepared: {aggregate_key: (curves, errors)} computed beforehand
    (e.g. in the background); aggregates missing there are computed here."""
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
    x_by_col = {v.col: v for v in variables if v.role == "x"}
    first_x = next((v for v in variables if v.role == "x"), None)
    fvar = next((v for v in variables if v.role == "f"), None)
    fvals, f_error = _file_values(fvar, results)
    colors, color_map = _file_colors(nfiles, opts, fvals)
    style = STYLES[opts.style]

    rows = sorted({v.row for v in ys})
    cols = sorted({v.col for v in ys})
    gs = fig.add_gridspec(len(rows), len(cols))
    cells = sorted({(v.row, v.col) for v in ys}, key=lambda rc: (rc[1], rc[0]))
    col_axes: dict[int, list] = defaultdict(list)
    line_axes = []
    notes = [f_error] if f_error else []

    value_axes = []  # axes with lines coloured by the file value (Mean per file value)
    first_ax = None
    for r, c in cells:
        ax = fig.add_subplot(gs[rows.index(r), cols.index(c)])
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
        members = [v for v in ys if (v.row, v.col) == (r, c)]

        xvar = x_by_col.get(c, first_x)
        xs: list[Any] = []
        for _, values in results:
            try:
                xs.append(None if xvar is None else _x_for(values.get(xvar.name)))
            except Exception as e:  # noqa: BLE001
                xs.append(e)
        ax._npyviewer_xlabel = xvar.name if xvar is not None else "index"

        errors: list[str] = []
        heat = [v for v in members if v.display == "heatmap"]
        lines = [v for v in members if v.display != "heatmap"]  # per file or aggregated
        if heat:
            errors += _plot_heatmap(fig, ax, heat[0], results, xs, fvar, opts)
            errors += [f"{v.name}: only one heatmap per subplot" for v in heat[1:]]
        for vi, var in enumerate(lines):
            if var.display in AGGREGATES:
                key = aggregate_key(var, xvar, fvar, opts)
                if prepared is not None and key in prepared:
                    curves, agg_errors = prepared[key]
                else:
                    curves, agg_errors = compute_aggregate(var, results, xs, fvals, fvar, opts)
                errors += agg_errors
                if curves:
                    _plot_aggregate(ax, var, vi, curves, fvals, fvar, opts, style)
                if var.display == "mean_by_f" and fvals is not None:
                    value_axes.append(ax)
                continue
            for fi, (label, values) in enumerate(results):
                try:
                    if isinstance(xs[fi], Exception):
                        raise xs[fi]
                    if nfiles == 1:
                        _plot_lines(ax, var.name, values.get(var.name), xs[fi], style, opts)
                    else:
                        suffix = f" [{label}]" if len(lines) > 1 else ""
                        _plot_lines(ax, label if not suffix else var.name, values.get(var.name),
                                    xs[fi], style, opts, color=colors[fi],
                                    ls=LINESTYLES[vi % len(LINESTYLES)], suffix=suffix)
                except Exception as e:  # noqa: BLE001
                    errors.append(f"{var.name} [{label}]: {e}" if nfiles > 1 else f"{var.name}: {e}")
        if lines:
            line_axes.append(ax)

        if errors:
            shown = list(dict.fromkeys(errors))
            more = len(shown) - 6
            text = "\n".join(shown[:6]) + (f"\n… and {more} more" if more > 0 else "")
            ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center",
                    color="C3", fontsize="small", wrap=True,
                    bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"))
        if not heat and len(lines) <= 3:
            ax.set_ylabel(", ".join(v.name for v in lines))
        if opts.grid:
            ax.grid(True, alpha=0.3)
        handles = ax.get_legend_handles_labels()[0]
        has_aggregate = any(v.display in AGGREGATES for v in lines)
        if opts.legend and (1 < len(handles) or has_aggregate) and 0 < len(handles) <= MAX_LEGEND_ENTRIES:
            # loc="best" tests every data point against every legend position: with large
            # data that alone takes seconds, so use a fixed corner there
            points = sum(len(line.get_xdata()) for line in ax.lines)
            ax.legend(fontsize="small", loc="best" if points <= LEGEND_BEST_MAX_POINTS else "upper right")
        if opts.logy and not heat:
            ax.set_yscale("log")

    for c, axes in col_axes.items():
        for ax in axes[:-1]:
            ax.tick_params(labelbottom=False)
        axes[-1].set_xlabel(axes[-1]._npyviewer_xlabel)
        if opts.logx:
            axes[-1].set_xscale("log")

    per_file_axes = [a for a in line_axes if any(
        v.display == "lines" for v in ys if getattr(a, "_npyviewer_cell", None) == (v.row, v.col))]
    if color_map is not None and per_file_axes:
        norm, cmap = color_map
        axes = per_file_axes + [a for a in value_axes if a not in per_file_axes] if fvals is not None else per_file_axes
        fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=axes,
                     label=fvar.name if fvals is not None else "file #", shrink=0.9)
    elif value_axes:
        fig.colorbar(ScalarMappable(norm=_value_norm(fvals), cmap=opts.colormap()), ax=value_axes,
                     label=fvar.name, shrink=0.9)
    if notes:
        fig.suptitle("\n".join(notes), color="C3", fontsize="small")
