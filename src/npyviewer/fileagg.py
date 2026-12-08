"""Functions over all files for expressions: fmean(y, x), fstd, fmedian, fminimum, fmaximum, fsum, fcount.

    fmean(y)            the mean of y over all files of the figure, point by point
                        (all files must have the same length) - the same array for
                        every file, so  y - fmean(y)  subtracts the average curve
    fmean(y, x)         the same with x: the files are put on a common x grid
                        (grid="first": x of the first file, "union": evenly spaced
                        over all files' ranges, "overlap": only where all have data),
                        averaged there, and every file sees the result at its own x
    fstd / fmedian / fminimum / fmaximum / fsum / fcount   likewise (fcount: how many files
                        have a value at each point; fstd: population std, ddof=0)

    fstack(y)           all files' values stacked (files x points)
    by=<expression>     (all but fgroup/fvalues/gparam) within groups of files with the same value
    where=<expression>  only files where it is true count
    fgroup(v)           the number 0, 1, ... of the file's group (groups sorted by value)
    fvalues(v)          the sorted distinct values, the same for every file
    gparam("p", v, default=...)  the value of parameter p for the file's group, from the
                        table in Tools -> Group parameters (Variable.params), else the default

Missing points (NaN, or outside a file's x range) do not count. The arguments can be
any expressions, e.g. fmean(abs(fft.rfft(y))). A variable whose value is the same for
all files is drawn once.

How it works: expand() rewrites every such call into hidden variables - the
argument(s), computed per file (batched like any expression), and the aggregate,
computed once over all files (evaluation.py) - and the call itself into the name
of the aggregate. The functions below the expand() part are written so that an
exported script can copy them.
"""

import ast
import dataclasses

import numpy as np

FUNCTIONS = ("fmean", "fstd", "fmedian", "fminimum", "fmaximum", "fsum", "fcount", "fstack",
             "fgroup", "fvalues", "gparam")
_HOW = {"fmean": "mean", "fstd": "std", "fmedian": "median", "fminimum": "min", "fmaximum": "max",
        "fsum": "sum", "fcount": "count", "fstack": "stack",  # (np.fmin / np.fmax are NumPy's own)
        "fgroup": "group", "fvalues": "values", "gparam": "param"}
GRIDS = ("first", "union", "overlap")
PREFIX = "__f"


def uses_file_functions(expr: str) -> bool:
    return bool(expr) and any(f + "(" in expr.replace(" ", "") for f in FUNCTIONS)


@dataclasses.dataclass
class AggSpec:
    how: str           # "mean", "std", ..., "stack", "group", "values", "param"
    y: str             # name of the hidden variable with the argument (for group/values/param: the group value)
    x: str | None      # name of the hidden variable with x, or None
    grid: str
    by: str | None = None     # name of the hidden variable with the grouping value, or None
    where: str | None = None  # name of the hidden variable: only files where this is true count
    param: str | None = None  # gparam: the parameter's name
    default: str | None = None  # gparam: name of the hidden variable with the default value
    table: tuple = ()         # gparam: ((group label, text), ...) edited by the user


class _Rewriter(ast.NodeTransformer):
    def __init__(self, stem: str, params: dict | None = None):
        self.stem, self.count, self.hidden = stem, 0, []  # hidden: (name, expr or None, AggSpec or None)
        self.params = params or {}

    def visit_Call(self, node):
        self.generic_visit(node)  # inner calls first
        func = node.func
        if not (isinstance(func, ast.Name) and func.id in FUNCTIONS):
            return node
        fn = func.id
        if any(isinstance(a, ast.Starred) for a in node.args):
            raise ValueError(f"{fn}(): no *arguments")
        kws = {}
        for kw in node.keywords:
            if kw.arg is None or kw.arg in kws:
                raise ValueError(f"{fn}(): no **arguments or repeated options")
            kws[kw.arg] = kw.value
        args = list(node.args)
        param = None
        if fn == "gparam":
            if not args or not (isinstance(args[0], ast.Constant) and isinstance(args[0].value, str)
                                and args[0].value.isidentifier()):
                raise ValueError('gparam("name", group_value, default=...): the first argument is the '
                                 'parameter\'s name in quotes, e.g. gparam("p0", freq, default=[1, 2])')
            param = args.pop(0).value
            if len(args) != 1:
                raise ValueError('gparam("name", group_value, default=...) takes one group value')
            allowed = {"default"}
        elif fn in ("fgroup", "fvalues"):
            if len(args) != 1:
                raise ValueError(f"{fn}(value) takes one value per file (e.g. a frequency)")
            allowed = {"where"}
        elif fn == "fstack":
            if len(args) != 1:
                raise ValueError("fstack(y) takes just the values (all files must have the same shape)")
            allowed = {"by", "where"}
        else:
            if not 1 <= len(args) <= 2:
                raise ValueError(f"{fn}() takes the values and optionally x: {fn}(y) or {fn}(y, x)")
            allowed = {"grid", "by", "where"}
        bad = set(kws) - allowed
        if bad:
            raise ValueError(f"{fn}(): unknown option {', '.join(sorted(bad))} "
                             f"(options: {', '.join(sorted(allowed)) or 'none'})")
        grid = "first"
        if "grid" in kws:
            g = kws["grid"]
            if not (isinstance(g, ast.Constant) and g.value in GRIDS):
                raise ValueError(f"{fn}(): grid= is one of {', '.join(map(repr, GRIDS))}")
            grid = g.value
        k = self.count
        self.count += 1
        name = f"{self.stem}_{k}"

        def hidden(suffix, expr_node):
            self.hidden.append((name + suffix, ast.unparse(expr_node), None))
            return name + suffix

        yname = hidden("y", args[0])
        xname = hidden("x", args[1]) if len(args) == 2 else None
        byname = hidden("b", kws["by"]) if "by" in kws else None
        wname = hidden("w", kws["where"]) if "where" in kws else None
        dname = hidden("d", kws["default"]) if "default" in kws else None
        table = ()
        if param is not None:
            entries = self.params.get(param) or {}
            table = tuple(sorted((str(a), str(b)) for a, b in entries.items() if str(b).strip()))
        self.hidden.append((name, None, AggSpec(_HOW[fn], yname, xname, grid, byname, wname,
                                                param, dname, table)))
        return ast.copy_location(ast.Name(id=name, ctx=ast.Load()), node)


def expand(variables):
    """(variables with hidden ones inserted, {index: AggSpec}, {index of a public variable})."""
    out, aggs, public = [], {}, set()
    for vi, var in enumerate(variables):
        if var.is_expr and uses_file_functions(var.expr):
            try:
                tree = ast.parse(var.expr.strip(), mode="eval")
                rw = _Rewriter(f"{PREFIX}{vi}", getattr(var, "params", None))
                tree = rw.visit(tree)
                for name, expr, spec in rw.hidden:
                    hidden = dict(name=name, path=None, role="none")
                    if hasattr(var, "compute"):
                        hidden.update(compute="auto", remember=False)
                    if spec is None:
                        out.append(dataclasses.replace(var, expr=expr, **hidden))
                    else:  # placeholder; evaluation computes it over the files
                        aggs[len(out)] = spec
                        out.append(dataclasses.replace(var, expr="0", **hidden))
                if rw.hidden:
                    var = dataclasses.replace(var, expr=ast.unparse(tree))
            except ValueError as e:  # wrong use of fmean & co.: this message for every file
                var = dataclasses.replace(var, expr=f"__fileagg_error({str(e)!r})")
            except SyntaxError:
                pass  # evaluated as written: the syntax error is reported per file
        public.add(len(out))
        out.append(var)
    return out, aggs, public


def raise_error(message):
    raise ValueError(message)


def is_hidden(name: str) -> bool:
    return name.startswith(PREFIX)


# ---------------------------------------------------- the aggregation itself
# (also copied into exported scripts, together with heatmap_core's functions)
def over_files(how, ys, xs=None, grid="first", accumulate_fn=None):
    """Aggregate over files: returns (x0, result); x0 is None without xs.

    how: "mean", "std", "median", "min", "max", "sum" or "count".
    """
    if not ys:
        raise ValueError("no file has a value")
    if how == "stack":
        rows = [np.asarray(y) for y in ys]
        if any(r.shape != rows[0].shape for r in rows):
            raise ValueError("fstack(): the files' values have different shapes")
        return None, stack_rows(rows)
    if xs is None:
        rows = [np.asarray(y) for y in ys]
        shape = rows[0].shape
        if any(r.shape != shape for r in rows):
            raise ValueError("the files' values have different shapes - give x as well: f" + how + "(y, x)")
        if rows[0].ndim == 1 and rows[0].dtype.kind != "c" and how != "median":
            x0 = np.arange(shape[0], dtype=float)
            acc = (accumulate_fn or accumulate)(x0, [x0] * len(rows), rows)
            return None, _from_accumulated(acc, how)
        stack = stack_rows(rows)
        if stack.dtype.kind not in "fc":
            stack = stack.astype(float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            if how == "count":
                return None, (~np.isnan(stack)).sum(axis=0).astype(float)
            fn = {"mean": np.nanmean, "std": np.nanstd, "median": np.nanmedian, "min": np.nanmin,
                  "max": np.nanmax, "sum": np.nansum}[how]
            return None, fn(stack, axis=0)
    xs = [np.asarray(x, dtype=float) for x in xs]
    rows = [np.asarray(y) for y in ys]
    for x, r in zip(xs, rows):
        if r.ndim != 1 or x.shape != r.shape:
            raise ValueError("with x, every file needs 1-D values as long as its x")
        if r.dtype.kind == "c":
            raise ValueError("complex values with x: aggregate abs(), real or imag instead")
    x0 = xs[0] if grid == "first" else common_grid(xs, grid)
    if how == "median":
        stack = np.vstack([resample(x0, x, r) for x, r in zip(xs, rows)])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return x0, np.nanmedian(stack, axis=0)
    acc = (accumulate_fn or accumulate)(x0, xs, rows)
    return x0, _from_accumulated(acc, how)


def group_key(value):
    """A hashable key for grouping files by a value (numbers, strings, whole arrays)."""
    if isinstance(value, np.ndarray) and value.ndim > 0:
        import hashlib
        a = np.ascontiguousarray(value)
        return ("array", a.shape, a.dtype.str, hashlib.sha1(a.tobytes()).hexdigest())
    if isinstance(value, (np.generic, np.ndarray)):
        value = value.item()
    if isinstance(value, float) and value != value:
        return ("nan",)
    try:
        hash(value)
        return ("value", value)
    except TypeError:
        return ("repr", repr(value))


def group_label(value) -> str:
    """A short text naming a group value (the key of gparam tables)."""
    key = group_key(value)
    if key[0] == "array":
        return f"array {key[1]} #{key[3][:8]}"
    if key[0] == "nan":
        return "nan"
    v = key[1]
    if isinstance(v, float) and v == int(v) and abs(v) < 1e15:
        return str(int(v)) if not isinstance(v, bool) else repr(v)
    return repr(v) if not isinstance(v, str) else v


def _sort_key(item):
    value = item[1]
    v = value.item() if isinstance(value, (np.generic, np.ndarray)) and np.ndim(value) == 0 else value
    if isinstance(v, (bool, int, float)) and v == v:
        return (0, float(v), "")
    if isinstance(v, str):
        return (1, 0.0, v)
    return (2, 0.0, group_label(value))


def groups_of(bs) -> list:
    """The distinct group values, sorted (numbers, then strings, then the rest):
    [(group_key, a value of the group, how many)]."""
    seen = {}
    for b in bs:
        k = group_key(b)
        if k in seen:
            seen[k][2] += 1
        else:
            seen[k] = [k, b, 1]
    return [tuple(e) for e in sorted(seen.values(), key=_sort_key)]


def group_numbers(bs) -> list[int]:
    """fgroup(): for every file the number (0, 1, ...) of its group in sorted order."""
    index = {k: g for g, (k, _, _) in enumerate(groups_of(bs))}
    return [index[group_key(b)] for b in bs]


def group_values(bs):
    """fvalues(): the sorted distinct values (an array if possible)."""
    values = [v for _, v, _ in groups_of(bs)]
    try:
        out = np.array(values)
        if out.dtype != object and out.ndim >= 1:
            return out
    except (ValueError, TypeError):
        pass
    return values


def over_files_by(how, ys, xs, bys, grid="first", accumulate_fn=None):
    """Aggregate within groups of files with the same `bys` value: for every file
    (x0, result) of its group - the same objects for all files of a group."""
    groups = {}
    for k, b in enumerate(bys):
        groups.setdefault(group_key(b), []).append(k)
    out = [None] * len(ys)
    for members in groups.values():
        g_ys = [ys[k] for k in members]
        g_xs = [xs[k] for k in members] if xs is not None else None
        result = over_files(how, g_ys, g_xs, grid, accumulate_fn)
        for k in members:
            out[k] = result
    return out


def _from_accumulated(acc, how):
    count, mean, m2, total, low, high = acc
    empty = count == 0
    with np.errstate(invalid="ignore", divide="ignore"):
        if how == "count":
            return count.astype(float)
        value = {"mean": mean, "sum": total, "min": low, "max": high,
                 "std": np.sqrt(m2 / np.where(empty, 1, count))}[how]
        return np.where(empty, np.nan, value)


def at_file(x0, result, x):
    """What one file sees: the result itself, or interpolated at the file's x."""
    if x0 is None or x is None:
        return result
    x = np.asarray(x, dtype=float)
    if x is x0 or _same_grid(x0, x):
        return result
    if not np.all(np.diff(x0) > 0):  # np.interp needs increasing x
        o = np.argsort(x0)
        x0, result = x0[o], result[o]
    return np.interp(x, x0, result, left=np.nan, right=np.nan)


import warnings  # noqa: E402 - used by over_files (kept next to it for exported scripts)

from .heatmap_core import _same_grid, accumulate, common_grid, resample, stack_rows  # noqa: E402
