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

from . import __version__, expressions, fileagg, heatmap_core, layout, overlays, userscript
from .expressions import HELPERS, expression_names
from .plotspec import HEATMAPS, MARKS, Variable
from .render import HEAT_DUPLICATE_MODES, LINESTYLES, MAX_LEGEND_ENTRIES, STYLES, PlotOptions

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


def _file_function_depth(expr: str) -> int:
    """How deeply fmean & co. are nested in an expression (0: not used)."""
    import ast
    if not fileagg.uses_file_functions(expr):
        return 0
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError:
        return 0

    def depth(node):
        inner = max((depth(c) for c in ast.iter_child_nodes(node)), default=0)
        is_f = isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in fileagg.FUNCTIONS
        return inner + 1 if is_f else inner
    return depth(tree)


def _add_over_files(s, depth: int, params: dict | None = None) -> None:
    """fmean & co. for the script: compute() runs over all files in passes; each
    pass records the functions' arguments, then the aggregates are computed."""
    fns = [heatmap_core._same_grid, heatmap_core.resample, heatmap_core._steps, heatmap_core.common_grid,
           heatmap_core.rows_view, heatmap_core.stack_rows, heatmap_core._on_grid, heatmap_core._block_stats,
           heatmap_core.merge_accumulated, heatmap_core.accumulate, fileagg.over_files,
           fileagg._from_accumulated, fileagg.at_file, fileagg.group_key, fileagg.over_files_by,
           fileagg.group_label, fileagg._sort_key, fileagg.groups_of, fileagg.group_values]
    s.add("# " + "-" * 60 + " functions over all files")
    s.add("import warnings")
    for fn in fns:
        s.blank(2)
        s.add(*inspect.getsource(fn).rstrip().split("\n"))
    s.blank(2)
    s.add("class _OverFiles:",
          f'{INDENT}"""fmean(y[, x]) & co.: compute() runs over all files a few times; each run',
          f"{INDENT}records the arguments of every call (by its order within compute()), then",
          f'{INDENT}the aggregates are computed. Until then the calls give NaN of the right shape."""',
          f"{INDENT}args, results, call, file = {{}}, {{}}, 0, 0",
          "",
          f"{INDENT}def __call__(self, how, y, x=None, grid='first', by=None, where=None):",
          f"{INDENT*2}key = (self.call, how, grid)",
          f"{INDENT*2}self.call += 1",
          f"{INDENT*2}self.args.setdefault(key, []).append((y, x, by, where))",
          f"{INDENT*2}if key in self.results:",
          f"{INDENT*3}x0, result = self.results[key][self.file]",
          f"{INDENT*3}return at_file(x0, result, x)",
          f"{INDENT*2}if how == 'group':",
          f"{INDENT*3}return 0",
          f"{INDENT*2}return np.full(np.shape(y), np.nan) if how != 'values' else np.atleast_1d(y)",
          "",
          f"{INDENT}def aggregate(self, key, args):",
          f"{INDENT*2}how = key[1]",
          f"{INDENT*2}keep = [k for k, a in enumerate(args) if a[3] is None or bool(np.ravel(a[3])[0])]  # where=",
          f"{INDENT*2}ys = [args[k][0] for k in keep]",
          f"{INDENT*2}if how == 'values':  # fvalues(): the sorted distinct values",
          f"{INDENT*3}return [(None, group_values(ys))] * len(args)",
          f"{INDENT*2}if how == 'group':  # fgroup(): the number of the file's group",
          f"{INDENT*3}index = {{k: g for g, (k, _, _) in enumerate(groups_of(ys))}}",
          f"{INDENT*3}return [(None, index.get(group_key(a[0]), -1)) for a in args]",
          f"{INDENT*2}xs = [args[k][1] for k in keep] if args[0][1] is not None else None",
          f"{INDENT*2}if args[0][2] is not None:  # by=: within groups of files",
          f"{INDENT*3}per_file = over_files_by(how, ys, xs, [args[k][2] for k in keep], key[2])",
          f"{INDENT*3}found = {{group_key(args[k][2]): r for k, r in zip(keep, per_file)}}",
          f"{INDENT*3}return [found.get(group_key(a[2]), (None, np.nan)) for a in args]",
          f"{INDENT*2}return [over_files(how, ys, xs, key[2])] * len(args)")
    s.blank(2)
    s.add("_over = _OverFiles()")
    for f in fileagg.FUNCTIONS:
        if f == "fstack":
            s.add(f"def {f}(y, by=None, where=None): return _over('stack', y, by=by, where=where)")
        elif f in ("fgroup", "fvalues"):
            s.add(f"def {f}(value, where=None): return _over({fileagg._HOW[f]!r}, value, where=where)")
        elif f == "gparam":
            continue  # a plain function (below the variables)
        else:
            s.add(f"def {f}(y, x=None, grid='first', by=None, where=None): "
                  f"return _over({fileagg._HOW[f]!r}, y, x, grid, by, where)")
    if params is not None:
        s.blank(2)
        s.add("# gparam(): the values per group (Tools -> Group parameters in the viewer)",
              "GROUP_PARAMS = {")
        for name, table in params.items():
            s.add(f"{name!r}: {{", indent=1)
            for label, text in table.items():
                s.add(f"{label!r}: {text!r},", indent=2)
            s.add("},", indent=1)
        s.add("}", "", "",
              "def gparam(name, value, default=None):",
              f'{INDENT}"""The value of `name` for the group with this value (texts are Python expressions)."""',
              f"{INDENT}text = GROUP_PARAMS.get(name, {{}}).get(group_label(value))",
              f"{INDENT}return default if text is None else eval(text, globals())")
    s.blank(2)
    s.add("def compute_all(raw):",
          f"{INDENT}for _ in range({depth}):  # = how deeply fmean & co. are nested",
          f"{INDENT*2}_over.args = {{}}",
          f"{INDENT*2}for k, d in enumerate(raw):",
          f"{INDENT*3}_over.call, _over.file = 0, k",
          f"{INDENT*3}compute(d, FILES[k])",
          f"{INDENT*2}_over.results = {{key: _over.aggregate(key, args) for key, args in _over.args.items()}}",
          f"{INDENT}out = []",
          f"{INDENT}for k, d in enumerate(raw):",
          f"{INDENT*2}_over.call, _over.file = 0, k",
          f"{INDENT*2}out.append(compute(d, FILES[k]))",
          f"{INDENT}return out")
    s.blank(2)


# ---------------------------------------------------------------- exporter ---
class _Script:
    def __init__(self):
        self.lines: list[str] = []
        self.base = 0  # extra indent (inside a loop over split panels)

    def add(self, *lines: str, indent: int = 0) -> None:
        for line in lines:
            self.lines.append(INDENT * (indent + self.base) + line if line else "")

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
    fixes: list | None = None,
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
    user_used = False
    root_keys = set()
    for ds in files:
        if isinstance(ds.data, dict):
            root_keys |= {k for k in ds.data if isinstance(k, str) and k.isidentifier()
                          and not keyword.iskeyword(k)}
    defined: set[str] = set()
    path_names: list[str] = []  # the file's path & co. used in expressions
    for var in variables:
        if var.is_expr:
            for n in expression_names(var.expr):
                if n in defined or n == "d":
                    continue
                if n in root_keys:
                    if n not in top_keys:
                        top_keys.append(n)
                elif n in expressions.USER_NAMES:
                    user_used = True
                elif n in HELPERS:
                    if n not in helpers:
                        helpers.append(n)
                elif n == "j":
                    need_j = True
                elif n in fileagg.FUNCTIONS:
                    pass  # defined with the functions over all files
                elif n in ("file_path", "folder", "file_name", "path_parts"):
                    if n not in path_names:
                        path_names.append(n)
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
    s.add("import warnings",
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
    if user_used:
        s.add("# " + "-" * 50 + " your user functions (Tools -> User functions)")
        s.add(*userscript.source_for_export().rstrip().split("\n"))
        s.add("# " + "-" * 50 + " end of your user functions")
        s.blank(2)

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
    if path_names:
        s.add("def compute(d, file_path):",
              f'{INDENT}"""All plot variables of one file (d = the content of the file, file_path = where it is)."""')
        code = {"file_path": "file_path = str(file_path)", "folder": "folder = Path(file_path).parent.name",
                "file_name": "file_name = Path(file_path).stem", "path_parts": "path_parts = Path(file_path).parts"}
        for n in ("file_path", "folder", "file_name", "path_parts"):
            if n in path_names or n == "file_path":
                s.add(code[n], indent=1)
    else:
        s.add("def compute(d, file_path=None):", f'{INDENT}"""All plot variables of one file (d = the content of the file)."""')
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
    agg_depth = max((_file_function_depth(v.expr) for v in variables if v.is_expr), default=0)
    if agg_depth:
        uses_gparam = any(v.is_expr and "gparam" in v.expr for v in variables)
        params = {}
        for v in variables:
            for name, table in (getattr(v, "params", None) or {}).items():
                params.setdefault(name, {}).update(table)
        _add_over_files(s, agg_depth, params if uses_gparam else None)
        s.add("raw = [load(f) for f in FILES]",
              "data = compute_all(raw)  # one dict of variables per file (two-step: fmean & co. need all files)")
    else:
        s.add("data = [compute(load(f), f) for f in FILES]  # one dict of variables per file")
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
    from .render import _is_heat
    heat_vars = [v for v in ys if v.display not in MARKS and _is_heat(v, results)]
    use_layers = any(v.layer for v in ys)
    lay_props = ((opts.layout or {}).get("subplots", {}) or {}) if layout.is_active(getattr(opts, "layout", None)) else {}
    need_overlays = any(v.display in MARKS for v in ys) or any(
        str((p or {}).get("lines", "") or "").strip() for p in lay_props.values()) or any(
        (v.label or "").strip() not in ("", "-") for v in ys)
    line_vars = [v for v in ys if v.display in ("lines", "line") and v not in heat_vars]  # one line per file

    per_file_needed = set()
    if fvar is not None:
        per_file_needed.add(fvar.name)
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
    by_value = False
    if heat_vars or use_cmap_lines:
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

    if any(v.split or v.only for v in ys) or (layout.is_active(getattr(opts, "layout", None))
                                              and layout.repeats(opts.layout)):
        lists = ["data", "labels", "colors", "color_values", *sorted(per_file_needed)]
        s.blank(2)
        s.add("# Plot setup -> Files: split into panels / only some files",
              f"FILE_LISTS = {lists!r}  # what belongs to the files, in their order",
              "", "",
              "def keep_files(idx):",
              f'{INDENT}"""Make data & co. hold only the files idx; returns what to restore with globals().update()."""',
              f"{INDENT}g = globals()",
              f"{INDENT}saved = {{n: g[n] for n in FILE_LISTS if n in g}}",
              f"{INDENT}for n, value in saved.items():",
              f"{INDENT*2}g[n] = [value[i] for i in idx] if isinstance(value, list) else np.asarray(value)[idx]",
              f"{INDENT}return saved",
              "", "",
              "def true_files(name):",
              f"{INDENT}return [i for i, v in enumerate(data) if np.size(v[name]) == 1 and bool(np.ravel(v[name])[0])]",
              "", "",
              "def split_files(name):",
              f'{INDENT}"""[(panel title, file indices)] for the groups of files with the same value of `name` (not None)."""',
              f"{INDENT}groups = {{}}",
              f"{INDENT}for i, v in enumerate(data):",
              f"{INDENT*2}if v[name] is None:  # left out (groups not chosen)",
              f"{INDENT*3}continue",
              f"{INDENT*2}value = np.asarray(v[name])",
              f"{INDENT*2}groups.setdefault(value.item() if value.size == 1 else value.tobytes(), []).append(i)",
              f"{INDENT}keys = sorted(groups, key=lambda k: (0, float(k), '') if isinstance(k, (int, float)) else (1, 0.0, str(k)))",
              f"{INDENT}return [(f'{{name}} = {{k:g}}' if isinstance(k, float) else f'{{name}} = {{k}}', groups[k]) for k in keys]")

    helpers_needed = []  # the viewer's own functions, copied verbatim
    if heat_vars:
        helpers_needed += [heatmap_core.edges, heatmap_core._same_grid, heatmap_core.resample,
                           heatmap_core.combine_rows, heatmap_core.heatmap]
    for fn in dict.fromkeys(helpers_needed):
        s.blank(2)
        s.add(*inspect.getsource(fn).rstrip().split("\n"))
    if use_layers:  # Plot setup -> Layer
        s.blank(2)
        s.add("def set_layers(ax, drawn):",
              f'{INDENT}"""Plot setup -> Layer: what each variable drew, in the order of the layers (higher on top)."""',
              f"{INDENT}levels = sorted({{layer for layer, _ in drawn}})",
              f"{INDENT}width = 2.4 / len(levels)  # (below the spines, 2.5)",
              f"{INDENT}for layer, artists in drawn:",
              f"{INDENT * 2}k = levels.index(layer)",
              f"{INDENT * 2}for a in artists:",
              f"{INDENT * 3}a.set_zorder(k * width + min(max(a.get_zorder(), 0.0), 4.0) / 4.0 * width * 0.9)")
    if need_overlays:  # lines over subplots (Layout... -> Lines, styles Vertical / Horizontal lines)
        s.blank(2)
        s.add("import re", "")
        s.add(f"OVERLAY_NAMES = {{k: getattr(np, k) for k in {tuple(k for k in overlays.OVERLAY_NAMES if k != 'np')!r}}}",
              'OVERLAY_NAMES["np"] = np')
        for obj in (overlays.overlay_entries, overlays.parse_overlay, overlays.overlay_values, overlays._Names,
                    overlays.overlay_eval, overlays.overlay_style, overlays._numbers, overlays.draw_overlays,
                    overlays.legend_text):
            s.blank(2)
            s.add(*inspect.getsource(obj).rstrip().split("\n"))
        s.blank(2)
        s.add("def file_value(name):",
              f'{INDENT}"""A variable for the Lines: the same for all (these) files -> that value, else the distinct numbers."""',
              f"{INDENT}if not data or name not in data[0]:",
              f"{INDENT*2}raise KeyError(name)",
              f"{INDENT}return overlay_values([v[name] for v in data])")
    if heat_vars:
        s.blank(2)
        s.add("def colorbar_beside(mesh, ax, label):",
              f'{INDENT}"""A colour bar right of ax (in a nested layout: in a slot of its own)."""',
              f"{INDENT}from matplotlib.gridspec import GridSpecFromSubplotSpec",
              f"{INDENT}spec = ax.get_subplotspec()",
              f"{INDENT}if spec is not None and isinstance(spec.get_gridspec(), GridSpecFromSubplotSpec):",
              f"{INDENT*2}sub = spec.subgridspec(1, 2, width_ratios=[20, 1], wspace=0.02)",
              f"{INDENT*2}ax.set_subplotspec(sub[0, 0])",
              f"{INDENT*2}return fig.colorbar(mesh, cax=fig.add_subplot(sub[0, 1]), label=label)",
              f"{INDENT}return fig.colorbar(mesh, ax=ax, label=label)")

    # -------- figure
    rows_ = sorted({v.row for v in ys})
    cols_ = sorted({v.col for v in ys})
    cells = sorted({(v.row, v.col) for v in ys}, key=lambda rc: (rc[1], rc[0]))
    s.blank(2)
    s.add("# " + "-" * 70 + " figure")
    text_size = float(getattr(opts, "text_size", 0) or 0)
    if text_size:
        s.add(f"plt.rcParams['font.size'] = {text_size:g}  # base text size (pt)")
    size_note = f"  # {figsize[0] * 2.54:.1f} x {figsize[1] * 2.54:.1f} cm"
    s.add(f"fig = plt.figure(figsize=({figsize[0]:.2f}, {figsize[1]:.2f}), layout=\"constrained\"){size_note}")
    from .render import SPACINGS
    pads = SPACINGS.get(getattr(opts, "spacing", "Normal"))
    if pads is not None and getattr(opts, "spacing", "Normal") != "Normal":
        s.add(f"fig.get_layout_engine().set(w_pad={pads[0]:.4f}, h_pad={pads[1]:.4f}, wspace={pads[2]}, "
              f"hspace={pads[3]})  # spacing: {opts.spacing}")
    if fixes:
        s.add("# In the viewer, 'Avoid overlaps' also did (not repeated here; check the figure's size and text):")
        for f in fixes[:15]:
            s.add(f"#   - {f}")
    if not layout.is_active(getattr(opts, "layout", None)):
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
    for r, c in (cells if not layout.is_active(getattr(opts, "layout", None)) else []):
        ax = f"ax_r{r}c{c}"
        share = ""
        if first_ax is not None:
            if opts.share_x_all:
                share += f", sharex={first_ax}"
            elif c in col_first:
                share += f", sharex={col_first[c]}"
            if opts.share_y_all:
                share += f", sharey={first_ax}"
        split = _split_of([v for v in ys if (v.row, v.col) == (r, c)])
        if split:
            _emit_split_axes(s, ax, f"gs[{rows_.index(r)}, {cols_.index(c)}]", share, split, opts)
        else:
            s.add(f"{ax} = fig.add_subplot(gs[{rows_.index(r)}, {cols_.index(c)}]{share})")
        if opts.share_y_all and first_ax is not None and cols_.index(c) > 0:
            s.add(f"{ax}.tick_params(labelleft=False)")
        first_ax = first_ax or ax
        col_first.setdefault(c, ax)
        col_last[c] = ax

    def emit_cell(ax, members, xvar, title, logy, legend=""):
        heat = [v for v in members if v in heat_vars]
        lines = [v for v in members if v not in heat_vars]
        xs_sample = None
        if xvar is not None:
            xv = _sample(xvar.name, results)
            xs_sample = np.asarray(xv).squeeze() if xv is not None else None
        s.blank()
        s.add(f"# --- {title}: " + ", ".join(v.name for v in members))

        def only_start(var):
            if var.only:
                s.add(f"saved_only = keep_files(true_files({var.only!r}))  # only files where {var.only} is true")

        def only_end(var):
            if var.only:
                s.add("globals().update(saved_only)")

        layered = use_layers and any(v.layer for v in members)
        if layered:
            s.add("drawn = []  # (layer, what a variable drew)")

        def layer_start():
            if layered:
                s.add(f"before = set({ax}.get_children())")

        def layer_end(var):
            if layered:
                s.add(f"drawn.append(({var.layer}, [a for a in {ax}.get_children() if a not in before]))")

        if heat:
            only_start(heat[0])
            layer_start()
            _emit_heatmap(s, ax, heat[0], xvar, results, opts)
            layer_end(heat[0])
            only_end(heat[0])
            if len(heat) > 1:
                s.add(f"# (also set as heatmap here in the viewer: {', '.join(v.name for v in heat[1:])})")

        n_handles = 0
        for vi, var in enumerate(lines):
            only_start(var)
            layer_start()
            if not _emit_rows_as_lines(s, ax, var, xvar, results, style_kw):
                n_handles += _emit_lines(s, ax, var, vi, len(lines), xvar, xs_sample,
                                         _sample(var.name, results), opts, style_kw, nfiles)
            layer_end(var)
            only_end(var)
        if layered:
            s.add(f"set_layers({ax}, drawn)")
        if any(v.display in ("lines", "line") for v in lines):
            line_axes.append(ax)
        if lines:
            if not heat and len(lines) <= 3:
                s.add(f"{ax}.set_ylabel({', '.join(v.name for v in lines)!r})")
        if opts.grid:
            s.add(f"{ax}.grid(True, alpha=0.3)")
        legend = (legend or "auto").lower()
        own = any((v.label or "").strip() not in ("", "-") for v in members)
        if legend in ("on", "outside") or (legend == "auto" and opts.legend and (
                1 < n_handles <= MAX_LEGEND_ENTRIES or (own and n_handles))):
            where = ', loc="upper left", bbox_to_anchor=(1.02, 1.0)' if legend == "outside" else ""
            s.add(f"handles = dict(zip(*{ax}.get_legend_handles_labels()[::-1]))  # (one entry per text)",
                  f'{ax}.legend(handles.values(), handles.keys(), fontsize="small"{where})')
        if logy and lines and not heat:
            s.add(f'{ax}.set_yscale("log")')
        return heat, lines

    if layout.is_active(getattr(opts, "layout", None)):
        layout_cbar = use_cmap_lines or by_value  # a column of its own at the right
        copied = _emit_layout(s, opts, variables, ys, emit_cell, colorbar=layout_cbar)
        names_ = layout.names(opts.layout)
        split_axes = {f"ax_{n}" for n in names_ if _split_of(
            [v for v in ys if (v.cell if v.cell in names_ else names_[0]) == n])} | set(copied)
        for lst in (line_axes, value_axes):
            lst[:] = [f"*axes_{a}" if a in split_axes else a for a in lst]
    else:
        for r, c in cells:
            members = [v for v in ys if (v.row, v.col) == (r, c)]
            args = (f"ax_r{r}c{c}", members, x_by_col.get(c, first_x), f"row {r}, column {c}", opts.logy)
            if _split_of(members):
                _emit_split_loop(s, args[0], lambda a=args: emit_cell(*a))
                for lst in (line_axes, value_axes):
                    lst[:] = [f"*axes_{a}" if a == args[0] else a for a in lst]
            else:
                emit_cell(*args)

    s.blank()
    for c in (cols_ if not layout.is_active(getattr(opts, "layout", None)) else []):
        first, last = col_first[c], col_last[c]
        col_cells = [(r, cc) for r, cc in cells if cc == c]
        col_axes = [f"ax_r{r}c{cc}" for r, cc in col_cells]
        split_axes = {f"ax_r{r}c{cc}" for r, cc in col_cells if _split_of([v for v in ys if (v.row, v.col) == (r, cc)])}
        for a in col_axes[:-1]:
            if a in split_axes:
                s.add(f"for a in axes_{a}:", f"{INDENT}a.tick_params(labelbottom=False)")
            else:
                s.add(f"{a}.tick_params(labelbottom=False)")
        xvar = x_by_col.get(c, first_x)
        xlabel = repr(xvar.name if xvar else 'index')
        if last in split_axes:  # the bottom row of panels
            s.add(f"for k, a in enumerate(axes_{last}):",
                  f"{INDENT}if k + ncols_{last} < len(axes_{last}):",
                  f"{INDENT*2}a.tick_params(labelbottom=False)",
                  f"{INDENT}else:",
                  f"{INDENT*2}a.set_xlabel({xlabel})")
        else:
            s.add(f"{last}.set_xlabel({xlabel})")
        if opts.logx:
            s.add(f'{first}.set_xscale("log")')
    by_f = fvar is not None and fvar.name in per_file_needed
    if layout.is_active(getattr(opts, "layout", None)) and (use_cmap_lines or by_value):
        # free layout: the colour bar in its own column (nested axes confuse fig.colorbar(ax=[...]))
        line_axes = ["cax=fig.add_subplot(slots[None])"] if line_axes else []
        value_axes = ["cax=fig.add_subplot(slots[None])"] if value_axes and not line_axes else []
    if line_axes and line_axes[0].startswith("cax="):
        label = fvar.name if by_f else "file #"
        s.add(f"fig.colorbar(ScalarMappable(norm=line_norm, cmap=cmap), {line_axes[0]}, label={label!r})")
    elif value_axes and value_axes[0].startswith("cax="):
        s.add(f"fig.colorbar(ScalarMappable(norm=value_norm, cmap=cmap), {value_axes[0]}, label={fvar.name!r})")
    elif use_cmap_lines and line_axes:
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


def _emit_layout(s, opts, variables, ys, emit_cell, colorbar: bool = False) -> list:
    """A free layout (layout.py): the grid as data, axes per subplot, settings per subplot.
    Blocks repeated per group of files: a loop over the groups. Returns the names of
    axes that exist once per copy (lists axes_<name>)."""
    from matplotlib.figure import Figure as _Figure
    spec = opts.layout
    names = layout.names(spec)
    props = spec.get("subplots", {}) or {}
    reps = layout.repeats(spec)
    clean = {"grid": spec.get("grid", ""), "heights": spec.get("heights", ""), "widths": spec.get("widths", "")}
    s.add("import re", "", "", "class LayoutError(ValueError):", f"{INDENT}pass", "")
    s.add(f"NAME = re.compile({layout.NAME.pattern!r})", f"ALL = {layout.ALL!r}  # the whole layout, repeated per group")
    fns = [layout._rows, layout.parse, layout._boxes, layout._ratios, layout.names]
    fns += [layout.arrangement, layout.instances] if (reps or colorbar) else [layout.slots]
    for fn in fns:
        s.blank(2)
        s.add(*inspect.getsource(fn).rstrip().split("\n"))
    s.blank(2)
    s.add("LAYOUT = {")
    for k, v in clean.items():
        s.add(f"{k!r}: {v!r},", indent=1)
    s.add("}")
    default = names[0]
    block_of = {}  # leaf -> repeated block
    cb = ", colorbar=True" if colorbar else ""
    if reps:
        probe = layout.instances(_Figure(), spec, {b: (1, r["arrange"], r["ncols"]) for b, r in reps.items()})
        block_of = {n: lst[0][1][0] for n, lst in probe.items() if lst and lst[0][1] is not None}
        for b, r in reps.items():
            s.add(f"groups_{b} = split_files({r['by']!r})  # {b} is drawn once per group of files with the same {r['by']}")
        counts = ", ".join(f"{b!r}: (len(groups_{b}), {r['arrange']!r}, {r['ncols']})" for b, r in reps.items())
        s.add(f"slots = instances(fig, LAYOUT, {{{counts}}}{cb})  # name -> [(slot, (block, copy) or None, top row)]")
        slot_of = lambda n: f"slots[{n!r}][0][0]"  # noqa: E731
    elif colorbar:
        s.add("slots = instances(fig, LAYOUT, {}, colorbar=True)  # name -> [(slot, None, top row)]")
        slot_of = lambda n: f"slots[{n!r}][0][0]"  # noqa: E731
    else:
        s.add("slots = slots(fig, LAYOUT)")
        slot_of = lambda n: f"slots[{n!r}]"  # noqa: E731
    drawn = {n for n in names if any((v.cell if v.cell in names else default) == n for v in ys)}  # (empty ones: blank)
    plain = [n for n in names if n not in block_of and n in drawn]
    for name in plain:
        split = _split_of([v for v in ys if (v.cell if v.cell in names else default) == name])
        if split:
            _emit_split_axes(s, f"ax_{name}", slot_of(name), "", split, opts)
        else:
            s.add(f"ax_{name} = fig.add_subplot({slot_of(name)})")
    for key in ("sharex", "sharey"):
        groups: dict[str, list] = {}
        for name in plain:
            g = str(props.get(name, {}).get(key, "") or "").strip()
            if g:
                groups.setdefault(g, []).append(name)
        if (opts.share_x_all and key == "sharex") or (opts.share_y_all and key == "sharey"):
            groups = {"all": plain}
        for members in groups.values():
            for n in members[1:]:
                s.add(f"ax_{n}.{key}(ax_{members[0]})")
    xvars = [v for v in variables if v.role == "x"]

    def cells_of(v):
        return [c.strip() for c in str(getattr(v, "cell", "") or "").split(",") if c.strip()]

    def cell(name, in_copy):
        p = props.get(name, {}) or {}
        members = [v for v in ys if (v.cell if v.cell in names else default) == name]
        left = [v for v in members if v.axis != "right"]
        right = [v for v in members if v.axis == "right" and v.display not in HEATMAPS]
        xvar = next((v for v in xvars if name in cells_of(v)), None) or next(
            (v for v in xvars if not any(c in names for c in cells_of(v))), None) or (xvars[0] if xvars else None)
        ax = f"ax_{name}"
        split = _split_of(members)
        if in_copy:
            if split:
                s.add(f"# ({', '.join(v.name for v in members if v.split)}: split by {split} in the viewer - "
                      "not repeated inside a repeated block here)")
            _emit_layout_cell(s, opts, emit_cell, ax, p, left, right, xvar, name, False)
        elif split:
            _emit_split_loop(s, ax, lambda a=(ax, p, left, right, xvar, name, True): _emit_layout_cell(s, opts, emit_cell, *a))
        else:
            _emit_layout_cell(s, opts, emit_cell, ax, p, left, right, xvar, name, False)

    for name in plain:
        cell(name, False)
    copied = []
    for b, r in reps.items():
        leaves = [n for n in names if block_of.get(n) == b and n in drawn]
        s.blank()
        s.add(*[f"axes_ax_{n} = []" for n in leaves])
        s.add(f"for k, (title, idx) in enumerate(groups_{b}):  # one copy of {b} per group, with only its files")
        s.base += 1
        for n in leaves:
            s.add(f"ax_{n} = fig.add_subplot(slots[{n!r}][k][0])", f"axes_ax_{n}.append(ax_{n})")
        s.add("saved_split = keep_files(idx)")
        for n in leaves:
            cell(n, True)
            own = (props.get(n, {}) or {}).get("title")
            s.add(f"if slots[{n!r}][k][2]:  # top row of the copy: the group in the title",
                  f'{INDENT}ax_{n}.set_title(title' + (f' + {": " + own!r}' if own else "") + ', fontsize="small")')
        s.add("globals().update(saved_split)")
        s.base -= 1
        copied += [f"ax_{n}" for n in leaves]
    return copied


def _emit_layout_cell(s, opts, emit_cell, ax, p, left, right, xvar, name, split) -> None:
    emit_cell(ax, left, xvar, f"subplot {name}", opts.logy or bool(p.get("logy")), str(p.get("legend", "") or ""))
    if str(p.get("lines", "") or "").strip():
        s.add(f"for err in draw_overlays({ax}, {p['lines']!r}, file_value):  # Lines (x = ..., y = ..., line(...))",
              f"{INDENT}print(err)")
        if any(overlays.parse_overlay(e)[3] for e in overlays.overlay_entries(p["lines"]) if _parses(e)):
            s.add(f'{ax}.legend(fontsize="small")  # (with the labelled lines)')
    if right:
        s.add(f"{ax}_right = {ax}.twinx()  # second y axis")
        emit_cell(f"{ax}_right", right, xvar, f"subplot {name}, right y axis", bool(p.get("logy_right")))
        if p.get("ylabel_right"):
            s.add(f"{ax}_right.set_ylabel({p['ylabel_right']!r})")
        lo, hi = layout.number(p.get("ymin_right")), layout.number(p.get("ymax_right"))
        if lo is not None or hi is not None:
            s.add(f"{ax}_right.set_ylim({lo!r}, {hi!r})")
    s.add(f"{ax}.set_xlabel({(p.get('xlabel') or (xvar.name if xvar else 'index'))!r})")
    if p.get("ylabel"):
        s.add(f"{ax}.set_ylabel({p['ylabel']!r})")
    if p.get("title") and not split:
        s.add(f"{ax}.set_title({p['title']!r})")
    elif p.get("title"):
        s.add(f"title = {p['title'] + ': '!r} + title")
    if opts.logx or p.get("logx"):
        s.add(f'{ax}.set_xscale("log")')
    for axis in ("x", "y"):
        lo, hi = layout.number(p.get(f"{axis}min")), layout.number(p.get(f"{axis}max"))
        if lo is not None or hi is not None:
            s.add(f"{ax}.set_{axis}lim({lo!r}, {hi!r})")
    if p.get("equal"):
        s.add(f'{ax}.set_aspect("equal", adjustable="datalim")')
    for axis in ("x", "y"):
        n = layout.number(p.get(f"{axis}ticks"))
        if n is not None and n >= 1:
            s.add(f"{ax}.{axis}axis.set_major_locator(plt.MaxNLocator(nbins={max(1, int(n) - 1)}))")
    rot = layout.number(p.get("xrot"))
    if rot is not None:
        s.add(f'{ax}.tick_params(axis="x", labelrotation={rot:g})')


def _parses(entry) -> bool:
    try:
        overlays.parse_overlay(entry)
        return True
    except ValueError:
        return False


def _split_of(members) -> str:
    """The variable a subplot is split by (Plot setup -> Files), or ""."""
    return next((v.split for v in members if getattr(v, "split", "")), "")


def _emit_split_axes(s, ax, slot, share, split, opts) -> None:
    """Axes for a subplot split into one panel per group of files: axes_<ax>, panels_<ax>."""
    shy = f", sharey=axes_{ax}[0]" if opts.split_share_y else ""
    s.add(f"panels_{ax} = split_files({split!r})  # one panel per group of files with the same {split}",
          f"ncols_{ax} = int(np.ceil(np.sqrt(len(panels_{ax}))))",
          f"sub_{ax} = {slot}.subgridspec(int(np.ceil(len(panels_{ax}) / ncols_{ax})), ncols_{ax})",
          f"axes_{ax} = [fig.add_subplot(sub_{ax}[0, 0]{share})]",
          f"for k in range(1, len(panels_{ax})):",
          f"{INDENT}axes_{ax}.append(fig.add_subplot(sub_{ax}[k // ncols_{ax}, k % ncols_{ax}], "
          f"sharex=axes_{ax}[0]{shy}))",
          f"{ax} = axes_{ax}[0]")


def _emit_split_loop(s, ax, body) -> None:
    """Emit body() once per panel, with data & co. holding that panel's files."""
    s.blank()
    s.add(f"for k, (title, idx) in enumerate(panels_{ax}):  # every panel: only its group's files")
    s.base += 1
    s.add(f"{ax} = axes_{ax}[k]", "saved_split = keep_files(idx)")
    body()
    s.add(f'{ax}.set_title(title, fontsize="small")', "globals().update(saved_split)")
    s.base -= 1
    s.add(f"{ax} = axes_{ax}[0]")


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


def _emit_rows_as_lines(s, ax, var, xvar, results, style_kw) -> bool:
    """Style "Lines" of ONE 2-D array (the same for all files, e.g. fstack(y)): one line per
    row, as the viewer draws it. False: not such a value (drawn by _emit_lines)."""
    from .render import _is_map, _shared_value
    if var.display != "line":
        return False
    shared = _shared_value(var.name, results)
    if shared is None and len(results) == 1:
        shared = results[0][1].get(var.name)
    if not _is_map(shared):
        return False
    kw = {k: v for k, v in dict(style_kw).items() if not (k == "ls" and v == "-")}
    extra = "".join(f", {k}={v!r}" for k, v in kw.items())
    s.add(f"Z = np.asarray(data[0][{var.name!r}])  # one 2-D array: a line per row",
          (f"x = np.asarray(data[0][{xvar.name!r}], dtype=float)" if xvar is not None
           else "x = np.arange(Z.shape[1])"),
          "if Z.shape[1] != len(x) and Z.shape[0] == len(x):",
          f"{INDENT}Z = Z.T",
          "row_colors = colors if len(Z) == len(data) else plt.get_cmap('viridis')(np.linspace(0, 1, len(Z)))",
          "for k, row in enumerate(Z):",
          f"{INDENT}{ax}.plot(x, np.real(row), color=row_colors[k]{extra})")
    return True


def _emit_lines(s, ax, var, vi, n_vars, xvar, x_sample, sample, opts, style_kw, nfiles) -> int:
    """Writes the plot call(s) for one Y variable; returns the number of legend entries."""
    if var.display in MARKS:  # a line across the subplot at each value
        which, trans = ("vlines", "get_xaxis_transform") if var.display == "vlines" else ("hlines", "get_yaxis_transform")
        s.add(f"{ax}.{which}(np.ravel(file_value({var.name!r})), 0, 1, transform={ax}.{trans}(), "
              f"colors=\"C{vi % 10}\", linewidth=1.0, alpha=0.8, label={var.name!r})")
        return 1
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
        template = (var.label or "").strip()
        if template:  # the user's legend text (Plot setup -> Legend)
            first = not dashed and code == parts[0][0]
            if template == "-" or not first:
                k["label"] = "_nolegend_"
            else:
                file_code = "labels[i]" if nfiles > 1 else "labels[0]"
                k["label"] = _Raw(f"legend_text({template!r}, lambda n, v=v: v[n], "
                                  f"{{'name': {var.name!r}, 'file': {file_code}, 'n': 1}})")
        elif nfiles == 1:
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
    if (var.label or "").strip() not in ("", "-"):
        return 1  # (the same text: one entry - see the legend call)
    return lines_per_file * nfiles


def _coordinate_code(name: str, results, nr: int, nc: int):
    """(kind "1d"/"2d"/None, code) for heatmap positions from variable `name` - the same
    choice render.coordinates() makes, as code over `data`."""
    from .render import coordinates
    kind, value = coordinates(name, results, nr, nc)
    if kind == "error":
        return None, f"# {value}"
    from .render import _shared_value
    if _shared_value(name, results) is not None or len(results) == 1:
        return kind, f"np.asarray(data[0][{name!r}], dtype=float)"
    if all(np.ndim(v.get(name)) == 0 for _, v in results):
        return kind, f"np.array([float(np.ravel(v[{name!r}])[0]) for v in data])  # one per file (row)"
    if kind == "1d":
        return kind, f"np.asarray(data[0][{name!r}], dtype=float)  # (the same in every file)"
    return kind, f"np.vstack([v[{name!r}] for v in data]).astype(float)  # every file: its row's positions"


def _emit_heatmap(s, ax, var, xvar, results, opts) -> None:
    """One 2-D array (render.heat_value) as a heatmap, as the viewer draws it."""
    from .render import heat_data
    Z, note, rows = heat_data(var, results)
    if Z is None:
        s.add(f"# {var.name}: no 2-D value in the viewer - check compute()" + (f" ({note})" if note else ""))
        return
    nr, nc = Z.shape
    zcode = f"np.asarray(data[0][{var.name!r}])"
    all_results = results
    stacked = rows is not results  # Style "Heatmap" of 1-D arrays: one row per file (or group)
    if stacked:
        note = None
        if len(rows) != len(results):  # groups (e.g. fmean(y, by=T)): one row per group
            s.add(f"all_data, data = data, list({{id(v[{var.name!r}]): v for v in data}}.values())  # one file per group")
        zcode = f"np.vstack([v[{var.name!r}] for v in data])"
        results = rows
    if np.iscomplexobj(Z):
        f = {"Phase": "np.angle", "Re": "np.real", "Im": "np.imag"}.get(opts.complex_mode, "np.abs")
        zcode = f"{f}({zcode})"
    s.add(f"Z = {zcode}.astype(float)  # one 2-D array" + (f" ({note})" if note else ""))
    xk, xcode = ("1d", "np.arange(Z.shape[1], dtype=float)") if xvar is None else _coordinate_code(xvar.name, results, nr, nc)
    if xk is None:
        s.add(xcode, "x = np.arange(Z.shape[1], dtype=float)")
        xk = "1d"
    else:
        s.add(f"x = {xcode}")
    if xk == "1d":
        s.add("if len(x) != Z.shape[1] and len(x) == Z.shape[0]:", f"{INDENT}Z = Z.T  # x fits the other axis")
    source = var.heat_y if var.heat_y and not var.heat_y.startswith(":") else ""
    yk = "1d"
    if source:
        yk, ycode = _coordinate_code(source, results, nr, nc)
        if yk is None:
            s.add(ycode)
            source, yk = "", "1d"
        else:
            s.add(f"y = {ycode}")
    if not source:
        s.add("y = np.arange(Z.shape[0], dtype=float)  # row numbers")
    if opts.robust:
        s.add("vmin, vmax = np.nanpercentile(Z, [2, 98])")
    else:
        s.add("vmin, vmax = np.nanmin(Z), np.nanmax(Z)")
    s.add("norm = LogNorm(max(vmin, 1e-12), vmax)" if opts.log_color else "norm = Normalize(vmin, vmax)")
    log = bool(opts.logy and source)
    if xk == "1d" and yk == "1d":
        equal = opts.heat_rows == "Equal height" and bool(source)
        dup = HEAT_DUPLICATE_MODES.get(opts.heat_duplicates, "split")
        s.add(f"mesh = heatmap({ax}, [x] * len(Z), list(Z), y, equal_height={equal}, log={log}, "
              f"duplicates={dup!r}, cmap=cmap, norm=norm)  # rows as strips at their y")
    else:
        s.add("X = np.broadcast_to(x, Z.shape) if np.ndim(x) == 1 else x  # every point at its own position",
              "Y = np.broadcast_to(np.asarray(y)[:, None], Z.shape) if np.ndim(y) == 1 else y",
              f"mesh = {ax}.pcolormesh(X, Y, Z, shading='nearest', cmap=cmap, norm=norm, rasterized=True)")
        if log:
            s.add(f'{ax}.set_yscale("log")')
    s.add(f"colorbar_beside(mesh, {ax}, {var.name!r})")
    s.add(f"{ax}.set_ylabel({(source or 'row')!r})")
    if stacked and len(rows) != len(all_results):
        s.add("data = all_data")
