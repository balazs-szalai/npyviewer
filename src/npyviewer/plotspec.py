"""The plot setup: a list of variables (file data or expressions) and their roles."""

import json
import keyword
from dataclasses import asdict, dataclass, field
from dataclasses import replace as dataclasses_replace
from typing import Any

from .datapath import path_str, resolve
from .expressions import base_namespace, evaluate

ROLES = ("none", "x", "y", "f")
# "lines": one line per file - or, for one 2-D array (fstack(y), ...), a heatmap;
# "heatmap_proj": the heatmap with its projections. (Averages over files are expressions:
# fmean(y) & co.; old setups with the former "... of files" styles are converted.)
# "line": always lines (a 2-D array: one line per row); "heatmap": always a heatmap (a 2-D
# array, or the 1-D arrays of the files / groups stacked as its rows).
HEATMAPS = ("heatmap_proj",)
FORCED_HEATMAPS = ("heatmap", "heatmap_proj")
MARKS = ("vlines", "hlines")  # a vertical / horizontal line at each value (positions, e.g. f0 per file)
DISPLAYS = ("lines", "line", "heatmap", *HEATMAPS, *MARKS)
OLD_AGGREGATES = {  # old style -> [(name suffix, expression with {a} = the arguments)]
    "mean": [("mean", "fmean({a})")], "median": [("median", "fmedian({a})")], "sum": [("sum", "fsum({a})")],
    "mean_std": [("mean", "fmean({a})"), ("minus_std", "fmean({a}) - fstd({a})"), ("plus_std", "fmean({a}) + fstd({a})")],
    "minmax": [("mean", "fmean({a})"), ("min", "fminimum({a})"), ("max", "fmaximum({a})")],
    "mean_by_f": [("mean", "fmean({a})")]}


@dataclass
class Variable:
    name: str
    path: tuple | None = None   # item in the file, or …
    expr: str | None = None     # … an expression of other variables
    role: str = "none"          # "x", "y", "f" (scalar per file) or "none"
    row: int = 1                # subplot position (role "y")
    col: int = 1                # subplot column (roles "y" and "x")
    display: str = "lines"      # "lines" (2-D: heatmap), "heatmap_proj", "vlines" / "hlines" (role "y")
    heat_y: str = ""            # heatmap y positions: a variable name ("": row numbers)
    compute: str = "auto"       # expressions: "auto", "per_file" or "all_files" (evaluation.py)
    remember: bool = False      # keep results of earlier versions (expensive expressions)
    cell: str = ""              # subplot name in a free layout (layout.py); "" = the first / Row-Col
    axis: str = "left"          # "right": on the subplot's second y axis (free layouts)
    split: str = ""             # role "y": one panel per group of files with the same value of this variable
    only: str = ""              # role "y": drawn only for files where this variable is true
    params: dict = field(default_factory=dict)  # gparam("name", ...) values: {name: {group label: text}}
    label: str = ""             # role "y": legend text, e.g. "mean, f1 = {f1:g}" ("": automatic, "-": not in the legend)
    layer: int = 0              # role "y": drawing order in its subplot (higher: on top; all 0: automatic)

    @property
    def is_expr(self) -> bool:
        return self.expr is not None

    def definition(self) -> str:
        return self.expr if self.is_expr else path_str(self.path)


def evaluate_all(variables: list[Variable], root: Any) -> dict[str, Any]:
    """Value (or the Exception raised) for every variable, in order.

    Expressions can use earlier variables, top-level keys of the file (if they
    are valid Python names) and ``d`` for the whole file.
    """
    ns = base_namespace()
    ns["d"] = root
    if isinstance(root, dict):
        for k, v in root.items():
            if isinstance(k, str) and k.isidentifier() and not keyword.iskeyword(k):
                ns[k] = v
    out: dict[str, Any] = {}
    for var in variables:
        try:
            if var.is_expr:
                value = evaluate(var.expr, ns)
            else:
                if root is None:
                    raise ValueError("no file loaded")
                value = resolve(root, var.path)
        except Exception as e:  # noqa: BLE001 - reported to the user
            value = e
        out[var.name] = value
        if not isinstance(value, Exception):
            ns[var.name] = value
    return out


def available_names(variables: list[Variable], root: Any) -> list[str]:
    names = [v.name for v in variables] + ["file_path", "folder", "file_name", "path_parts"]
    if isinstance(root, dict):
        names += [k for k in root if isinstance(k, str) and k.isidentifier() and k not in names]
    return names


# ------------------------------------------------------------ persistence ---
def _encode_key(k):
    return list(k) if isinstance(k, tuple) else k


def _decode_key(k):
    return tuple(k) if isinstance(k, list) else k


def to_json(variables: list[Variable]) -> str:
    items = []
    for v in variables:
        d = asdict(v)
        d["path"] = None if v.path is None else [_encode_key(k) for k in v.path]
        items.append(d)
    try:
        return json.dumps(items)
    except TypeError:  # exotic dict keys: drop the variables we cannot store
        return json.dumps([i for i in items if _is_jsonable(i)])


def _is_jsonable(obj) -> bool:
    try:
        json.dumps(obj)
        return True
    except TypeError:
        return False


def from_json(text: str) -> list[Variable]:
    out = []
    try:
        items = json.loads(text)
    except (ValueError, TypeError):
        return out
    for d in items:
        try:
            path = d.get("path")
            out.append(Variable(
                name=d["name"],
                path=None if path is None else tuple(_decode_key(k) for k in path),
                expr=d.get("expr"),
                role=d.get("role", "none") if d.get("role") in ROLES else "none",
                row=int(d.get("row", d.get("subplot", 1))),
                col=int(d.get("col", 1)),
                display=d.get("display", "lines") if d.get("display") in DISPLAYS or d.get("display") in OLD_AGGREGATES
                else "lines",
                # (the old per-file heatmap: "heatmap" with ":name" / ":index" rows - now just lines / heatmap)
                heat_y="" if str(d.get("heat_y", "") or "").startswith(":") else str(d.get("heat_y", "") or ""),
                compute=d.get("compute", "auto") if d.get("compute") in ("auto", "per_file", "all_files") else "auto",
                remember=bool(d.get("remember", False)),
                cell=str(d.get("cell", "") or ""),
                axis="right" if d.get("axis") == "right" else "left",
                split=str(d.get("split", "") or ""),
                only=str(d.get("only", "") or ""),
                params={str(k): {str(a): str(b) for a, b in v.items()}
                        for k, v in (d.get("params") or {}).items() if isinstance(v, dict)},
                label=str(d.get("label", "") or ""),
                layer=int(d.get("layer", 0) or 0),
            ))
        except (KeyError, TypeError, ValueError):
            continue
    return convert_old_aggregates(out)


def convert_old_aggregates(variables: list[Variable]) -> list[Variable]:
    """Setups from before: a Y with the style "Mean of files" & co. becomes that variable
    (no longer drawn) plus expressions fmean(y, x) & co. in its place - the same curves."""
    names = {v.name for v in variables}
    out = []
    for v in variables:
        funcs = OLD_AGGREGATES.get(v.display)
        if funcs is None:
            out.append(v)
            continue
        first_x = next((x for x in variables if x.role == "x"), None)
        xvar = next((x for x in variables if x.role == "x" and x.col == v.col), first_x)
        by = None
        if v.display == "mean_by_f":
            by = next((f.name for f in variables if f.role == "f"), None)
        drawn = dataclasses_replace(v, role="none", display="lines")
        out.append(drawn)
        for new, template in funcs:
            name = f"{v.name}_{new}"
            k = 2
            while name in names:
                name, k = f"{v.name}_{new}{k}", k + 1
            names.add(name)
            args = v.name + (f", {xvar.name}" if xvar is not None else "") + (f", by={by}" if by else "")
            out.append(dataclasses_replace(v, name=name, path=None, expr=template.format(a=args), display="lines",
                                           heat_y="", split="", only="", params={}, label=""))
    return out


def used_names(variables: list[Variable], layout_spec: dict | None = None) -> set[str]:
    """The variables the figure itself uses: X, Y and the file value, the heatmap y, split /
    only of the Ys, the layout's repeat-per-group variables and names in its Lines. (What
    these need in turn is found by the evaluation.)"""
    import re
    names = {v.name for v in variables}
    out = set()
    for v in variables:
        if v.role in ("x", "y", "f"):
            out.add(v.name)
        if v.role == "y":
            out |= {n for n in (v.heat_y, v.split, v.only) if n}
            out |= set(re.findall(r"[A-Za-z_][A-Za-z_0-9]*", v.label or "")) & names  # legend text
    spec = layout_spec or {}
    try:
        from . import layout
        if layout.is_active(spec):
            out |= {r["by"] for r in layout.repeats(spec).values()}
            for p in (spec.get("subplots") or {}).values():
                text = str((p or {}).get("lines", "") or "")
                out |= set(re.findall(r"[A-Za-z_][A-Za-z_0-9]*", text)) & names
            for text in (spec.get("titles") or {}).values():  # block titles with {values}
                out |= set(re.findall(r"[A-Za-z_][A-Za-z_0-9]*", str(text or ""))) & names
    except Exception:  # noqa: BLE001 - then the layout's names are simply not counted
        pass
    return out & names
