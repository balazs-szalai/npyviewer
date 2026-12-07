"""Addressing items inside a loaded file by a path of keys."""

import keyword
import re
from typing import Any

import numpy as np

Path = tuple  # tuple of keys: dict keys, list indices, field names, index tuples


def resolve(root: Any, path: Path) -> Any:
    obj = root
    for key in path:
        if isinstance(obj, (set, frozenset)):
            obj = sorted(obj)
        obj = obj[key]
    return obj


def _fmt_key(key) -> str:
    if isinstance(key, str):
        return key
    if isinstance(key, tuple):
        return "[" + ", ".join(map(str, key)) + "]"
    if isinstance(key, (int, np.integer)):
        return f"[{key}]"
    return repr(key)


def path_str(path: Path) -> str:
    return " / ".join(_fmt_key(k) for k in path) if path else "(whole file)"


def to_identifier(text: str) -> str:
    name = re.sub(r"\W+", "_", text).strip("_") or "v"
    if name[0].isdigit():
        name = "v" + name
    if keyword.iskeyword(name):
        name += "_"
    return name


def name_for_path(path: Path) -> str:
    """A short variable name: last string key, plus indices that follow it."""
    if not path:
        return "data"
    parts = []
    for key in reversed(path):
        if isinstance(key, str):
            parts.append(key)
            break
        parts.append(_fmt_key(key).strip("[]").replace(", ", "_"))
    return to_identifier("_".join(reversed(parts)))


def unique_name(base: str, taken: set[str]) -> str:
    base = to_identifier(base)
    if base not in taken:
        return base
    i = 2
    while f"{base}_{i}" in taken:
        i += 1
    return f"{base}_{i}"
