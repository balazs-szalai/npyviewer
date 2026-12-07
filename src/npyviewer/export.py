"""Export the current figure as a standalone, editable Python script.

The script does not depend on npyviewer: it loads the files, computes the
plot variables in a plain ``compute(d)`` function and draws the figure with
explicit matplotlib calls, specialised for the current setup (data shapes,
complex data, number of files, options). It is meant as a starting point
for fine-tuning.
"""

import inspect
import io
import keyword
import tokenize
from datetime import datetime
from typing import Any

import numpy as np

from . import __version__, heatmap_core
from .expressions import HELPERS, expression_names
from .plotspec import AGGREGATES, Variable
from .render import AGG_GRID_MODES, AGGREGATE_LABELS, HEAT_DUPLICATE_MODES, LINESTYLES, MAX_LEGEND_ENTRIES, STYLES, PlotOptions

INDENT = "    "


# --------------------------------------------------------------- analysis ---
def _key_code(key) -> str:
    if isinstance(key, tuple):
        return "[" + ", ".join(map(repr, key)) + "]"
    return f"[{key!r}]"


def _path_code(path: tuple) -> str:
    return "d" + "".join(_key_code(k) for k in path)


def _sample(name: str, results) -> Any:
    for _, values in results:
        v = values.get(name)
        if v is not None and not isinstance(v, Exception):
            return v
    return None


def _kw(**kw) -> str:
    return ", ".join(f"{k}={v!r}" if not isinstance(v, _Raw) else f"{k}={v}" for k, v in kw.items())


class _Raw(str):
    """A keyword value written as code, not as a literal."""


# ---------------------------------------------------------------- exporter ---
class _Script:
    def __init__(self):
        self.lines: list[str] = []

    def add(self, *lines: str, indent: int = 0) -> None:
        for line in lines:
            self.lines.append(INDENT * indent + line if line else "")

    def blank(self, n: int = 1) -> None:
        self.lines.extend([""] * n)

    def text(self) -> str:
        out: list[str] = []
        for line in self.lines:  # at most two blank lines in a row
            if line == "" and len(out) >= 2 and out[-1] == "" and out[-2] == "":
                continue
            out.append(line)
        return "\n".join(out).rstrip() + "\n"


def export_script(
    variables: list[Variable],
    files: list,                 # Dataset objects included in the figure
    results: list[tuple[str, dict]],
    opts: PlotOptions,
    allow_pickle: bool,
    encoding: str = "ASCII",
    figsize: tuple[float, float] = (10.0, 7.0),
) -> str:
    s = _Script()
    var_names = {v.name for v in variables}
    ys = [v for v in variables if v.role == "y"]
    nfiles = len(files)

    # -------- which names do the expressions need?
    top_keys: list[str] = []
    np_names: list[str] = []
    helpers: list[str] = []
    need_j = False
    root_keys = set()
    for ds in files:
        if isinstance(ds.data, dict):
            root_keys |= {k for k in ds.data if isinstance(k, str) and k.isidentifier()
                          and not keyword.iskeyword(k)}
    defined: set[str] = set()
    for var in variables:
        if var.is_expr:
            for n in expression_names(var.expr):
                if n in defined or n == "d":
                    continue
                if n in root_keys:
                    if n not in top_keys:
                        top_keys.append(n)
                elif n in HELPERS:
                    if n not in helpers:
                        helpers.append(n)
                elif n == "j":
                    need_j = True
                elif n in ("pi", "e") or (hasattr(np, n) and not n.startswith("_") and n != "np"):
                    if n not in np_names:
                        np_names.append(n)
        defined.add(var.name)

    # -------- header
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    s.add('"""Figure exported from NPY Viewer',
          "",
          f"Generated {stamp} by NPY Viewer {__version__} from {nfiles} file{'s' * (nfiles != 1)}.",
          "This script does not need NPY Viewer - edit it freely:",
          "  1. FILES     - which files to load",
          "  2. compute() - the plot variables of one file",
          "  3. the figure - plain matplotlib",
          '"""')
    s.add("import warnings" if any(v.display == "heatmap" or v.display in AGGREGATES for v in ys) else "",
          "from pathlib import Path", "",
          "import matplotlib.pyplot as plt", "import numpy as np")
    s.add("from matplotlib.cm import ScalarMappable",
          "from matplotlib.colors import LogNorm, Normalize")
    if np_names:
        s.add(f"from numpy import {', '.join(sorted(np_names))}  # used in the expressions")
    s.blank(2)

    # -------- helper functions used in expressions
    for name in helpers:
        fn = HELPERS[name]
        if isinstance(fn, np.ufunc) or (getattr(np, getattr(fn, "__name__", ""), None) is fn):
            s.add(f"{name} = np.{fn.__name__}")
            continue
        try:
            src = inspect.getsource(fn).rstrip()
            if not src.startswith("def "):
                raise TypeError
            if fn.__name__ != name:
                src += f"\n\n\n{name} = {fn.__name__}"
            s.add(*src.split("\n"))
        except (TypeError, OSError):
            s.add(f"# TODO: '{name}' is a helper from npyviewer/expressions.py - copy its definition here")
        s.blank(2)
    if need_j:
        s.add("j = 1j")
    if helpers or need_j:
        s.blank()

    # -------- files and loading
    s.add("# " + "-" * 70 + " files")
    s.add("FILES = [")
    for ds in files:
        p = str(ds.path)
        s.add(f'r"{p}",' if '"' not in p and not p.endswith("\\") else f"{p!r},", indent=1)
    s.add("]")
    if files:
        folder = files[0].path.parent
        if all(ds.path.parent == folder for ds in files):
            s.add(f'# or e.g.: FILES = sorted(Path(r"{folder}").glob("*.npy"))')
    s.blank(2)
    s.add("def load(path):",
          f'{INDENT}"""Load a .npy / .npz file; a dict saved with np.save comes back as the dict."""')
    enc = f", encoding={encoding!r}" if encoding != "ASCII" else ""
    s.add(f"obj = np.load(path, allow_pickle={bool(allow_pickle)}{enc})", indent=1)
    s.add("if isinstance(obj, np.lib.npyio.NpzFile):", indent=1)
    s.add("with obj:", indent=2)
    s.add("return {k: unwrap_0d(obj[k]) for k in obj.files}", indent=3)
    s.add("return unwrap_0d(obj)", indent=1)
    s.blank(2)
    s.add("def unwrap_0d(a):",
          f'{INDENT}"""np.save(dict) stores a 0-d object array: return the dict itself."""',
          f"{INDENT}if isinstance(a, np.ndarray) and a.dtype == object and a.shape == ():",
          f"{INDENT}{INDENT}return a.item()",
          f"{INDENT}return a")
    s.blank(2)

    # -------- compute()
    s.add("# " + "-" * 70 + " variables")
    s.add("def compute(d):", f'{INDENT}"""All plot variables of one file (d = the content of the file)."""')
    for k in top_keys:
        s.add(f"{k} = d[{k!r}]", indent=1)
    for var in variables:
        code = var.expr if var.is_expr else _path_code(var.path)
        comment = f"  # {var.role.upper()}" if var.role in ("x", "y") else (
            "  # file value" if var.role == "f" else "")
        s.add(f"{var.name} = {code}{comment}", indent=1)
    if variables:
        s.add("return dict(" + ", ".join(f"{v.name}={v.name}" for v in variables) + ")", indent=1)
    else:
        s.add("return {}", indent=1)
    s.blank(2)
    s.add("data = [compute(load(f)) for f in FILES]  # one dict of variables per file")
    if all(ds.label == ds.path.stem for ds in files):
        s.add("labels = [Path(f).stem for f in FILES]")
    else:  # some file names repeat in different subfolders
        s.add("labels = [  # file names repeat in different folders, so the folder is included")
        for ds in files:
            s.add(f"{ds.label!r},", indent=1)
        s.add("]")
    if nfiles == 1:
        s.add("v = data[0]")

    if not ys:
        s.blank()
        s.add("# Nothing was plotted in the viewer (no Y variables).")
        s.add("fig, ax = plt.subplots()", "plt.show()")
        return s.text()

    # -------- per-file values, colours
    x_by_col = {v.col: v for v in variables if v.role == "x"}
    first_x = next((v for v in variables if v.role == "x"), None)
    fvar = next((v for v in variables if v.role == "f"), None)
    heat_vars = [v for v in ys if v.display == "heatmap"]
    line_vars = [v for v in ys if v.display == "lines"]      # one line per file
    agg_vars = [v for v in ys if v.display in AGGREGATES]    # one line from all files

    per_file_needed = set()
    if fvar is not None:
        per_file_needed.add(fvar.name)
    for hv in heat_vars:
        src = hv.heat_y or (fvar.name if fvar else ":name")
        if not src.startswith(":"):
            per_file_needed.add(src)
    per_file_needed &= var_names

    color_mode = opts.file_colors
    if color_mode == "Auto":
        color_mode = "Colormap" if nfiles > 10 else "Cycle"
    use_cmap_lines = nfiles > 1 and color_mode == "Colormap" and bool(line_vars)

    s.blank()
    if per_file_needed:
        s.add("# one number per file")
        for n in sorted(per_file_needed):
            s.add(f"{n} = np.array([float(np.ravel(v[{n!r}])[0]) for v in data])")
    by_value = any(v.display == "mean_by_f" for v in agg_vars)
    if heat_vars or use_cmap_lines or by_value:
        rev = ".reversed()" if opts.cmap_reverse else ""
        s.add(f"cmap = plt.get_cmap({opts.cmap!r}){rev}")
    if nfiles > 1 and line_vars:
        if use_cmap_lines:
            cv = fvar.name if fvar is not None and fvar.name in per_file_needed else "np.arange(len(data))"
            s.add(f"color_values = {cv}",
                  "line_norm = Normalize(color_values.min(), color_values.max())",
                  "colors = cmap(line_norm(color_values))  # one colour per file")
        else:
            s.add("colors = [f'C{i % 10}' for i in range(len(data))]  # one colour per file")

    helpers_needed = []  # the viewer's own functions, copied verbatim
    if heat_vars:
        helpers_needed += [heatmap_core.edges, heatmap_core._same_grid, heatmap_core.resample,
                           heatmap_core.combine_rows, heatmap_core.heatmap]
    if agg_vars:
        helpers_needed += [heatmap_core._same_grid, heatmap_core.resample, heatmap_core._steps,
                           heatmap_core.common_grid, heatmap_core.bin_rows, heatmap_core.rows_view, heatmap_core.stack_rows, heatmap_core._on_grid,
                           heatmap_core._block_stats, heatmap_core.merge_accumulated, heatmap_core.accumulate,
                           heatmap_core.finish_accumulated, heatmap_core.aggregate]
        if AGG_GRID_MODES.get(opts.agg_grid, "first") == "per_grid":
            helpers_needed.append(heatmap_core.group_by_grid)
    for fn in dict.fromkeys(helpers_needed):
        s.blank(2)
        s.add(*inspect.getsource(fn).rstrip().split("\n"))

    # -------- figure
    rows_ = sorted({v.row for v in ys})
    cols_ = sorted({v.col for v in ys})
    cells = sorted({(v.row, v.col) for v in ys}, key=lambda rc: (rc[1], rc[0]))
    s.blank(2)
    s.add("# " + "-" * 70 + " figure")
    s.add(f"fig = plt.figure(figsize=({figsize[0]:.1f}, {figsize[1]:.1f}), layout=\"constrained\")")
    s.add(f"gs = fig.add_gridspec({len(rows_)}, {len(cols_)})")
    style_kw = dict(STYLES[opts.style])
    col_first: dict[int, str] = {}
    col_last: dict[int, str] = {}
    line_axes: list[str] = []       # axes with one line per file
    value_axes: list[str] = []      # axes with lines coloured by the file value
    first_ax = None
    if opts.share_x_all or opts.share_y_all:
        s.add("# all subplots share " + " and ".join(
            a for a, on in (("x", opts.share_x_all), ("y", opts.share_y_all)) if on))
    for r, c in cells:
        ax = f"ax_r{r}c{c}"
        share = ""
        if first_ax is not None:
            if opts.share_x_all:
                share += f", sharex={first_ax}"
            elif c in col_first:
                share += f", sharex={col_first[c]}"
            if opts.share_y_all:
                share += f", sharey={first_ax}"
        s.add(f"{ax} = fig.add_subplot(gs[{rows_.index(r)}, {cols_.index(c)}]{share})")
        if opts.share_y_all and first_ax is not None and cols_.index(c) > 0:
            s.add(f"{ax}.tick_params(labelleft=False)")
        first_ax = first_ax or ax
        col_first.setdefault(c, ax)
        col_last[c] = ax

    for r, c in cells:
        ax = f"ax_r{r}c{c}"
        members = [v for v in ys if (v.row, v.col) == (r, c)]
        heat = [v for v in members if v.display == "heatmap"]
        lines = [v for v in members if v.display != "heatmap"]
        xvar = x_by_col.get(c, first_x)
        xs_sample = None
        if xvar is not None:
            xv = _sample(xvar.name, results)
            xs_sample = np.asarray(xv).squeeze() if xv is not None else None
        s.blank()
        s.add(f"# --- row {r}, column {c}: " + ", ".join(v.name for v in members))

        if heat:
            _emit_heatmap(s, ax, heat[0], xvar, xs_sample, results, fvar, opts, nfiles, per_file_needed)
            if len(heat) > 1:
                s.add(f"# (also set as heatmap here in the viewer: {', '.join(v.name for v in heat[1:])})")

        n_handles = 0
        for vi, var in enumerate(lines):
            if var.display in AGGREGATES:
                n_handles += _emit_aggregate(s, ax, var, vi, xvar, results, fvar, opts, style_kw,
                                             per_file_needed)
                if var.display == "mean_by_f" and fvar is not None and fvar.name in per_file_needed:
                    value_axes.append(ax)
            else:
                n_handles += _emit_lines(s, ax, var, vi, len(lines), xvar, xs_sample,
                                         _sample(var.name, results), opts, style_kw, nfiles)
        if any(v.display == "lines" for v in lines):
            line_axes.append(ax)
        if lines:
            if not heat and len(lines) <= 3:
                s.add(f"{ax}.set_ylabel({', '.join(v.name for v in lines)!r})")
        if opts.grid:
            s.add(f"{ax}.grid(True, alpha=0.3)")
        has_aggregate = any(v.display in AGGREGATES for v in lines)
        if opts.legend and (1 < n_handles or has_aggregate) and 0 < n_handles <= MAX_LEGEND_ENTRIES:
            s.add(f'{ax}.legend(fontsize="small")')
        if opts.logy and lines and not heat:
            s.add(f'{ax}.set_yscale("log")')

    s.blank()
    for c in cols_:
        first, last = col_first[c], col_last[c]
        col_axes = [f"ax_r{r}c{cc}" for r, cc in cells if cc == c]
        for a in col_axes[:-1]:
            s.add(f"{a}.tick_params(labelbottom=False)")
        xvar = x_by_col.get(c, first_x)
        s.add(f"{last}.set_xlabel({(xvar.name if xvar else 'index')!r})")
        if opts.logx:
            s.add(f'{first}.set_xscale("log")')
    by_f = fvar is not None and fvar.name in per_file_needed
    if use_cmap_lines and line_axes:
        label = fvar.name if by_f else "file #"
        axes = line_axes + [a for a in value_axes if a not in line_axes] if by_f else line_axes
        s.add(f"fig.colorbar(ScalarMappable(norm=line_norm, cmap=cmap), ax=[{', '.join(axes)}], "
              f"label={label!r}, shrink=0.9)")
    elif value_axes:
        s.add(f"fig.colorbar(ScalarMappable(norm=value_norm, cmap=cmap), ax=[{', '.join(value_axes)}], "
              f"label={fvar.name!r}, shrink=0.9)")
    s.blank()
    s.add("# fig.savefig(\"figure.pdf\")", "plt.show()")
    return s.text()


def _emit_aggregate(s, ax, var, vi, xvar, results, fvar, opts, style_kw, per_file) -> int:
    """One line (+ band) from all files, or one per file value; returns legend entries."""
    sample = _sample(var.name, results)
    if sample is None:
        s.add(f"# {var.name}: could not be evaluated in the viewer - check compute()")
        return 0
    y = np.asarray(sample)
    if y.ndim != 1:
        s.add(f"# {var.name}: only 1-D data can be aggregated over files (shape {y.shape})")
        return 0
    vcode = f"v[{var.name!r}]"
    if y.dtype.kind == "c":
        f = {"Phase": "np.angle", "Re": "np.real", "Im": "np.imag"}.get(opts.complex_mode, "np.abs")
        vcode = f"{f}({vcode})"
    s.add(f"rows = [{vcode} for v in data]")
    s.add(f"xs = [v[{xvar.name!r}] for v in data]" if xvar is not None
          else "xs = [np.arange(len(r)) for r in rows]")
    kw = {k: v for k, v in style_kw.items() if k != "ls"}
    ls = style_kw.get("ls", "-")
    if ls != "none":
        ls = LINESTYLES[vi % len(LINESTYLES)] if vi else "-"
    if ls != "-":
        kw["ls"] = ls
    extra = (_kw(**kw) + ", ") if kw else ""

    grid = AGG_GRID_MODES.get(opts.agg_grid, "first")
    grid_arg = "" if grid in ("first", "per_grid") else f", grid={grid!r}"
    if grid != "first":
        s.add(f"# files with different x: {opts.agg_grid}")

    if var.display == "mean_by_f":
        if fvar is None or fvar.name not in per_file:
            s.add(f"# {var.name}: 'Mean per file value' needs a File value variable")
            return 0
        F = fvar.name
        s.add(f"value_norm = Normalize({F}.min(), {F}.max() if {F}.max() > {F}.min() else {F}.min() + 1)")
        s.add(f"for value in np.unique({F}):  # one averaged line per {F}")
        s.add(f"idx = np.flatnonzero({F} == value)", indent=1)
        label = f'f"{var.name}, {F} = {{value:.4g}} ({{len(idx)}})"'
        if grid == "per_grid":
            s.add("groups = [[idx[k] for k in g] for g in group_by_grid([xs[i] for i in idx])]", indent=1)
            s.add("for g, sel in enumerate(groups):  # one line per x grid", indent=1)
            s.add('x, y, _, _ = aggregate([xs[i] for i in sel], [rows[i] for i in sel], "mean")', indent=2)
            s.add(f'{ax}.plot(x, y, color=cmap(value_norm(value)), {extra}'
                  f'label=f"{var.name}, {F} = {{value:.4g}} ({{len(sel)}})" + (f", x grid {{g + 1}}" if len(groups) > 1 else ""))',
                  indent=2)
        else:
            s.add(f'x, y, _, _ = aggregate([xs[i] for i in idx], [rows[i] for i in idx], "mean"{grid_arg})', indent=1)
            s.add(f'{ax}.plot(x, y, color=cmap(value_norm(value)), {extra}label={label})', indent=1)
        groups = set()
        for _, values in results:
            fv = values.get(F)
            if fv is not None and not isinstance(fv, Exception):
                groups.add(float(np.ravel(fv)[0]))
        return len(groups)

    what = AGGREGATE_LABELS[var.display]
    band = var.display in ("mean_std", "minmax")
    if grid == "per_grid":
        s.add("groups = group_by_grid(xs)  # files with identical x are averaged together")
        s.add("for g, idx in enumerate(groups):  # one line per x grid")
        s.add(f"x, y, low, high = aggregate([xs[i] for i in idx], [rows[i] for i in idx], {var.display!r})", indent=1)
        s.add(f'color = f"C{{g % 10}}" if len(groups) > 1 else "C{vi % 10}"', indent=1)
        s.add(f'line, = {ax}.plot(x, y, color=color, {extra}'
              f'label=f"{var.name} ({what} of {{len(idx)}} files" + (f", x grid {{g + 1}}" if len(groups) > 1 else "") + ")")',
              indent=1)
        if band:
            s.add(f"{ax}.fill_between(x, low, high, color=line.get_color(), alpha=0.25, linewidth=0)", indent=1)
        x_arrays = []  # how many grids (= legend entries) there are
        for _, values in results:
            xv = values.get(xvar.name) if xvar is not None else None
            if xv is not None and not isinstance(xv, Exception):
                x_arrays.append(np.asarray(xv))
        return len(heatmap_core.group_by_grid(x_arrays)) if x_arrays else 1
    s.add(f"x, y, low, high = aggregate(xs, rows, {var.display!r}{grid_arg})  # {what} over the files")
    s.add(f'line, = {ax}.plot(x, y, color="C{vi % 10}", {extra}'
          f'label=f"{var.name} ({what} of {{len(rows)}} files)")')
    if band:
        s.add(f"{ax}.fill_between(x, low, high, color=line.get_color(), alpha=0.25, linewidth=0)")
    return 1


def _complex_parts(expr: str, sample: np.ndarray, mode: str) -> list[tuple[str, str, bool]]:
    """(code, label prefix, dashed) for the parts of y to draw."""
    if sample.dtype.kind != "c":
        return [(expr, "", False)]
    return {
        "Re & Im": [(f"{expr}.real", "Re ", False), (f"{expr}.imag", "Im ", True)],
        "Abs": [(f"np.abs({expr})", "|·| ", False)],
        "Phase": [(f"np.angle({expr})", "arg ", False)],
        "Re": [(f"{expr}.real", "Re ", False)],
        "Im": [(f"{expr}.imag", "Im ", False)],
    }[mode]


def _emit_lines(s, ax, var, vi, n_vars, xvar, x_sample, sample, opts, style_kw, nfiles) -> int:
    """Writes the plot call(s) for one Y variable; returns the number of legend entries."""
    if sample is None:
        s.add(f"# {var.name}: could not be evaluated in the viewer - check compute()")
        return 0
    y = np.asarray(sample)
    ycode = f"v[{var.name!r}]"
    if y.ndim == 0:  # constant → horizontal line
        y_c = f"np.abs({ycode})" if y.dtype.kind == "c" else ycode
        if nfiles == 1:
            s.add(f"{ax}.axhline({y_c}, color=\"0.3\", ls=\":\", label={var.name!r})")
            return 1
        s.add("for i, v in enumerate(data):")
        s.add(f"{ax}.axhline({y_c}, color=colors[i], ls=\":\", label=labels[i])", indent=1)
        return nfiles
    if y.ndim == 2:
        if x_sample is not None and x_sample.ndim == 1:
            if y.shape[0] != len(x_sample) and y.shape[1] == len(x_sample):
                ycode += ".T"
        elif y.shape[0] < y.shape[1]:
            ycode += ".T"
    xcode = f"v[{xvar.name!r}], " if xvar is not None else ""
    two_d = y.ndim == 2

    kw = dict(style_kw)
    if nfiles > 1:
        if kw.get("ls") != "none":
            kw["ls"] = LINESTYLES[vi % len(LINESTYLES)]
        kw["color"] = _Raw("colors[i]")
    if kw.get("ls") == "-":
        del kw["ls"]
    parts = _complex_parts("col" if two_d else ycode, y, opts.complex_mode)
    lines_per_file = len(parts) * (y.shape[1] if two_d else 1)

    core = var.name + ("[{k}]" if two_d else "")
    body = []
    for code, prefix, dashed in parts:
        k = dict(kw)
        if dashed:  # imaginary part: same colour as the real part, dashed
            if k.get("ls", "-") != "none":
                k["ls"] = "--"
            k["alpha"] = 0.6
            if "color" not in k:
                k["color"] = _Raw("line.get_color()")
        if nfiles == 1:
            k["label"] = _Raw(f'f"{prefix}{core}"') if two_d else prefix + var.name
        elif n_vars > 1 or two_d:
            k["label"] = _Raw(f'f"{prefix}{core} [{{labels[i]}}]"')
        else:
            k["label"] = _Raw(f'f"{prefix}{{labels[i]}}"') if prefix else _Raw("labels[i]")
        call = f"{ax}.plot({xcode}{code}, {_kw(**k)})"
        needs_line = any(d for _, _, d in parts) and not dashed and "color" not in kw
        body.append(("line, = " if needs_line else "") + call)

    depth = 0
    if nfiles > 1:
        s.add("for i, v in enumerate(data):")
        depth += 1
    if two_d:
        s.add(f"for k, col in enumerate({ycode}.T):  # one line per column", indent=depth)
        depth += 1
    s.add(*body, indent=depth)
    return lines_per_file * nfiles


def _emit_heatmap(s, ax, var, xvar, x_sample, results, fvar, opts, nfiles, per_file) -> None:
    sample = _sample(var.name, results)
    if sample is None:
        s.add(f"# {var.name}: could not be evaluated in the viewer - check compute()")
        return
    y = np.asarray(sample)
    vcode = f"v[{var.name!r}]"
    if y.dtype.kind == "c":
        f = {"Phase": "np.angle", "Re": "np.real", "Im": "np.imag"}.get(opts.complex_mode, "np.abs")
        vcode = f"{f}({vcode})"
    xcode = f"v[{xvar.name!r}]" if xvar is not None else None

    if y.ndim == 2:  # every row of every file is a heatmap row
        if x_sample is not None and y.shape[1] != len(x_sample) and y.shape[0] == len(x_sample):
            vcode += ".T"
        s.add(f"rows = [row for v in data for row in {vcode}]")
        s.add(f"xs = [{xcode} for v in data for row in {vcode}]" if xcode
              else "xs = [np.arange(len(row)) for row in rows]")
        s.add("y = np.arange(len(rows))")
        ylabel, value_axis, names = "row", False, False
    else:
        s.add(f"rows = [{vcode} for v in data]")
        s.add(f"xs = [{xcode} for v in data]" if xcode else "xs = [np.arange(len(row)) for row in rows]")
        source = var.heat_y or (fvar.name if fvar is not None else ":name")
        if not source.startswith(":") and source not in per_file:
            s.add(f"# '{source}' (heatmap y axis in the viewer) is not a variable - using file names")
            source = ":name"
        if source.startswith(":"):
            s.add("y = np.arange(len(data))")
            ylabel, value_axis = ("file #" if source == ":index" else "file"), False
            names = source == ":name"
        else:
            s.add(f"y = {source}  # one value per file")
            ylabel, value_axis, names = source, True, False

    if opts.robust:
        s.add("vmin, vmax = np.nanpercentile(np.concatenate([np.ravel(r) for r in rows]), [2, 98])")
    else:
        s.add("all_values = np.concatenate([np.ravel(r) for r in rows])",
              "vmin, vmax = np.nanmin(all_values), np.nanmax(all_values)")
    if opts.log_color:
        s.add("norm = LogNorm(max(vmin, 1e-12), vmax)")
    else:
        s.add("norm = Normalize(vmin, vmax)")
    equal = opts.heat_rows == "Equal height" and value_axis
    log = opts.logy and value_axis
    dup = f", duplicates={HEAT_DUPLICATE_MODES.get(opts.heat_duplicates, 'split')!r}" if value_axis else ""
    s.add(f"mesh = heatmap({ax}, xs, rows, y, equal_height={equal}, log={log}{dup}, cmap=cmap, norm=norm)")
    s.add(f"fig.colorbar(mesh, ax={ax}, label={var.name!r})")
    s.add(f"{ax}.set_ylabel({ylabel!r})")
    if names and nfiles <= 30:
        s.add(f'{ax}.set_yticks(y, labels, fontsize="x-small")')
