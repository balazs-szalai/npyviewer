"""The plot setup: a list of variables (file data or expressions) and their roles."""

import json
import keyword
from dataclasses import asdict, dataclass
from typing import Any

from .datapath import path_str, resolve
from .expressions import base_namespace, evaluate

ROLES = ("none", "x", "y", "f")
# "lines": one line per file; aggregates: one line from all files; "heatmap"
AGGREGATES = ("mean", "mean_std", "median", "minmax", "sum", "mean_by_f")
DISPLAYS = ("lines", *AGGREGATES, "heatmap")


@dataclass
class Variable:
    name: str
    path: tuple | None = None   # item in the file, or …
    expr: str | None = None     # … an expression of other variables
    role: str = "none"          # "x", "y", "f" (scalar per file) or "none"
    row: int = 1                # subplot position (role "y")
    col: int = 1                # subplot column (roles "y" and "x")
    display: str = "lines"      # "lines", an aggregate over files, or "heatmap" (role "y")
    heat_y: str = ""            # heatmap y axis: "" auto, ":name", ":index" or a variable name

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
    names = [v.name for v in variables]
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
                display=d.get("display", "lines") if d.get("display") in DISPLAYS else "lines",
                heat_y=str(d.get("heat_y", "") or ""),
            ))
        except (KeyError, TypeError, ValueError):
            continue
    return out
