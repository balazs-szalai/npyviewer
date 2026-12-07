"""Saved figures: named snapshots of the plot setup and the figure options.

They are stored with the other settings (QSettings) and can be exported to /
imported from small JSON files.
"""

import json
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QSettings

from .plotspec import Variable, from_json, to_json

KEY = "figures/saved"
FILE_FORMAT = "npyviewer-figure"
FILE_SUFFIX = ".npyfig.json"


def snapshot(variables: list[Variable], options: dict) -> dict:
    """The part of a figure that is saved (variables as plain JSON data)."""
    return {"variables": json.loads(to_json(variables)), "options": dict(options)}


def same_figure(a: dict, b: dict) -> bool:
    return a.get("variables") == b.get("variables") and a.get("options") == b.get("options")


def variables_of(entry: dict) -> list[Variable]:
    return from_json(json.dumps(entry.get("variables", [])))


def describe(entry: dict) -> str:
    """Short summary, e.g. 'r, spec_map vs time, freq'."""
    ys = [v["name"] for v in entry.get("variables", []) if v.get("role") == "y"]
    xs = [v["name"] for v in entry.get("variables", []) if v.get("role") == "x"]
    text = ", ".join(ys) or "(nothing plotted)"
    return text + (f"  vs  {', '.join(xs)}" if xs else "")


class FigureStore:
    """Named figures, most recently saved first."""

    def _load(self) -> dict:
        try:
            data = json.loads(QSettings().value(KEY, "{}", type=str))
            return data if isinstance(data, dict) else {}
        except (TypeError, ValueError):
            return {}

    def _save(self, data: dict) -> None:
        QSettings().setValue(KEY, json.dumps(data))

    def names(self) -> list[str]:
        data = self._load()
        return sorted(data, key=lambda n: data[n].get("saved", ""), reverse=True)

    def get(self, name: str) -> dict | None:
        return self._load().get(name)

    def put(self, name: str, entry: dict) -> None:
        data = self._load()
        data[name] = {**entry, "saved": datetime.now().isoformat(timespec="microseconds")}
        self._save(data)

    def delete(self, name: str) -> None:
        data = self._load()
        data.pop(name, None)
        self._save(data)

    def rename(self, old: str, new: str) -> None:
        data = self._load()
        if old in data and new not in data:
            data[new] = data.pop(old)
            self._save(data)

    def find_same(self, entry: dict) -> str | None:
        """Name of a saved figure identical to `entry`, if any."""
        data = self._load()
        return next((n for n, e in data.items() if same_figure(e, entry)), None)

    def unique_name(self, base: str) -> str:
        names = set(self._load())
        if base not in names:
            return base
        i = 2
        while f"{base} ({i})" in names:
            i += 1
        return f"{base} ({i})"


# ------------------------------------------------------------------- files ---
def export_file(path, name: str, entry: dict) -> None:
    payload = {"format": FILE_FORMAT, "version": 1, "name": name,
               "variables": entry.get("variables", []), "options": entry.get("options", {})}
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def import_file(path) -> tuple[str, dict]:
    """(name, entry) from an exported figure file; raises ValueError if it is not one."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as e:
        raise ValueError(f"cannot read {Path(path).name}: {e}") from e
    except ValueError:  # also UnicodeDecodeError: not a text / JSON file at all
        payload = None
    if not isinstance(payload, dict) or payload.get("format") != FILE_FORMAT:
        raise ValueError(f"{Path(path).name} is not an NPY Viewer figure file")
    name = str(payload.get("name") or Path(path).name.removesuffix(FILE_SUFFIX))
    return name, {"variables": payload.get("variables", []), "options": payload.get("options", {})}
