"""Helpers that describe arbitrary loaded objects for display."""

import pprint
import reprlib
from typing import Any, Iterator

import numpy as np

_repr = reprlib.Repr()
_repr.maxlist = _repr.maxtuple = _repr.maxdict = _repr.maxset = 6
_repr.maxstring = _repr.maxother = 60

NUMERIC_KINDS = "biufc"  # bool, int, uint, float, complex


# ---------------------------------------------------------------- columns ---
def type_name(obj: Any) -> str:
    if isinstance(obj, np.ndarray):
        return "ndarray"
    if isinstance(obj, np.generic):
        return f"np.{type(obj).__name__}"
    return type(obj).__name__


def shape_str(obj: Any) -> str:
    if isinstance(obj, np.ndarray):
        return " × ".join(map(str, obj.shape)) or "0-d"
    if isinstance(obj, (dict, list, tuple, set, frozenset, str, bytes)):
        return f"len {len(obj)}"
    return ""


def dtype_str(obj: Any) -> str:
    if isinstance(obj, (np.ndarray, np.generic)):
        return str(obj.dtype)
    return ""


def preview(obj: Any, width: int = 80) -> str:
    if isinstance(obj, np.ndarray):
        if obj.dtype.names:
            s = "fields: " + ", ".join(obj.dtype.names)
        else:
            with np.printoptions(threshold=6, edgeitems=3, precision=4, linewidth=10**6):
                s = np.array2string(obj, separator=", ")
    elif isinstance(obj, dict):
        keys = [repr(k) for k in list(obj)[:8]]
        s = "{" + ", ".join(keys) + (", …" if len(obj) > 8 else "") + "}"
    else:
        s = _repr.repr(obj)
    s = " ".join(s.split())
    return s if len(s) <= width else s[: width - 1] + "…"


# ------------------------------------------------------------- tree shape ---
def is_container(obj: Any) -> bool:
    if isinstance(obj, (dict, list, tuple, set, frozenset)):
        return len(obj) > 0
    if isinstance(obj, np.ndarray):
        if obj.dtype.names:
            return True
        return obj.dtype == object and obj.ndim >= 1 and obj.size > 0
    return False


def child_count(obj: Any) -> int:
    if isinstance(obj, np.ndarray):
        return len(obj.dtype.names) if obj.dtype.names else obj.size
    return len(obj)


def iter_children(obj: Any) -> Iterator[tuple[str, Any, Any]]:
    """Yields (display name, key, child) so that obj[key] is child."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield (k if isinstance(k, str) else repr(k)), k, v
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield f"[{i}]", i, v
    elif isinstance(obj, (set, frozenset)):
        try:
            items = sorted(obj)
        except TypeError:
            items = list(obj)
        for i, v in enumerate(items):
            yield f"{{{i}}}", i, v
    elif isinstance(obj, np.ndarray):
        if obj.dtype.names:
            for name in obj.dtype.names:
                yield name, name, obj[name]
        elif obj.dtype == object:
            for idx in np.ndindex(obj.shape):
                yield "[" + ", ".join(map(str, idx)) + "]", idx, obj[idx]


# ------------------------------------------------------- arrays & stats ---
def as_array(obj: Any) -> np.ndarray | None:
    """Return a numeric/structured ndarray view of obj if it makes sense."""
    if isinstance(obj, np.ndarray):
        if obj.dtype.names or obj.dtype.kind in NUMERIC_KINDS or obj.dtype.kind in "SUMm":
            return obj
        return None
    if isinstance(obj, (list, tuple)) and obj:
        try:
            arr = np.asarray(obj)
        except (ValueError, TypeError):
            return None
        if arr.dtype.kind in NUMERIC_KINDS and arr.ndim >= 1:
            return arr
    return None


def is_plottable(arr: np.ndarray | None) -> bool:
    return (
        arr is not None
        and arr.dtype.names is None
        and arr.dtype.kind in NUMERIC_KINDS
        and arr.ndim >= 1
        and arr.size > 0
    )


def stats_lines(arr: np.ndarray, precision: int) -> list[str]:
    if arr.dtype.names or arr.dtype.kind not in NUMERIC_KINDS or arr.size == 0:
        return []
    p = precision
    if arr.dtype.kind == "b":
        n = int(np.count_nonzero(arr))
        return [f"True:   {n} / {arr.size}"]
    values = np.abs(arr) if arr.dtype.kind == "c" else arr
    label = " (of |z|)" if arr.dtype.kind == "c" else ""
    lines = []
    if values.dtype.kind == "f":
        finite = np.isfinite(values)
        n_nan = int(np.isnan(values).sum())
        n_inf = int(values.size - finite.sum() - n_nan)
        if n_nan or n_inf:
            lines.append(f"NaN:    {n_nan}    Inf: {n_inf}")
        values = values[finite]
        if values.size == 0:
            return lines
    lines += [
        f"min{label}:    {values.min():.{p}g}",
        f"max{label}:    {values.max():.{p}g}",
        f"mean{label}:   {values.mean():.{p}g}",
        f"std{label}:    {values.std():.{p}g}",
    ]
    return lines


def summary_text(obj: Any, precision: int = 6, max_chars: int = 200_000) -> str:
    lines = [f"Type:   {type_name(obj)}"]
    if isinstance(obj, np.ndarray):
        lines += [
            f"Shape:  {obj.shape}",
            f"dtype:  {obj.dtype}",
            f"Size:   {obj.size} elements, {obj.nbytes:,} bytes",
        ]
        if obj.dtype.names:
            lines.append("Fields: " + ", ".join(obj.dtype.names))
    elif isinstance(obj, (dict, list, tuple, set, frozenset, str, bytes)):
        lines.append(f"Length: {len(obj)}")

    arr = as_array(obj)
    if arr is not None and arr is not obj:
        lines.append(f"(converts to array: shape {arr.shape}, dtype {arr.dtype})")
    if arr is not None:
        lines += stats_lines(arr, precision)

    lines.append("")
    with np.printoptions(precision=precision, threshold=1000, edgeitems=5, linewidth=120):
        if isinstance(obj, np.ndarray):
            body = np.array2string(obj, separator=", ") if obj.ndim else repr(obj.item())
        else:
            body = pprint.pformat(obj, depth=3, width=120, compact=True, sort_dicts=False)
    if len(body) > max_chars:
        body = body[:max_chars] + "\n… (truncated)"
    return "\n".join(lines) + "\n" + body
