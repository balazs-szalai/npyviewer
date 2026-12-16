"""File -> Export as NPY Viewer script: the current state (how the files were opened, the
plot setup, the figure options and layout) as a Python script that uses npyviewer
(api.py) - the same parallel loading and computing, ready to be extended.

Unlike the standalone export (export.py), the files are opened the way they were opened
in the window: a folder stays a folder (new files in it are included next time), only
files chosen one by one are listed.
"""

from __future__ import annotations

import pprint
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from . import __version__
from .datapath import path_str
from .plotspec import Variable

DEFAULTS = Variable(name="_")


def _definition(var: Variable) -> str:
    if var.is_expr:
        return repr(var.expr)
    from .api import parse_path
    text = "file: " + path_str(var.path)
    if parse_path(text) == tuple(var.path):
        return repr(text)
    return repr(tuple(var.path))


def _options_code(var: Variable) -> str:
    out = []
    if var.role != "none":
        out.append(f"role={ {'x': 'x', 'y': 'y', 'f': 'file value'}.get(var.role, var.role)!r}")
    if var.cell:
        out.append(f"subplot={var.cell!r}")
    if var.role == "y" and var.axis != "left":
        out.append(f"axis={var.axis!r}")
    if var.display != "lines":
        out.append(f"style={var.display!r}")
    for attr in ("heat_y", "split", "only"):
        if getattr(var, attr):
            out.append(f"{attr}={getattr(var, attr)!r}")
    if var.role in ("x", "y") and not var.cell:
        if var.row != 1 and var.role == "y":
            out.append(f"row={var.row}")
        if var.col != 1:
            out.append(f"col={var.col}")
    if var.compute != "auto":
        out.append(f"compute={var.compute!r}")
    if var.remember:
        out.append("remember=True")
    if var.params:
        out.append(f"params={var.params!r}")
    if getattr(var, "label", ""):
        out.append(f"label={var.label!r}")
    if getattr(var, "layer", 0):
        out.append(f"layer={var.layer}")
    return ", ".join(out)


def _lit(text: str) -> str:
    """A path as a Python literal: r'C:\\data\\run1' rather than 'C:\\\\data\\\\run1'."""
    text = str(text)
    if "\\" in text and "'" not in text and not text.endswith("\\"):
        return "r'" + text + "'"
    return repr(text)


def _list(items) -> str:
    return "[" + ", ".join(_lit(i) for i in items) + "]"


def _rel(path: Path, folder: Path) -> str:
    try:
        return path.relative_to(folder).as_posix()
    except ValueError:
        return str(path)


def _loading_code(sources: list[dict], loaded: list[Path], included: list[Path], load_kw: dict) -> list[str]:
    """The lines that open the files (inside the main block, 4 spaces in)."""
    every = load_kw.get("every", 1)
    kw = "".join(f", {k}={v!r}" for k, v in load_kw.items() if k != "every")
    if every and every > 1:  # File -> Quick look in the viewer
        kw += f", every={every}"
    add_kw = f", every={every}" if every and every > 1 else ""
    keep = [str(p) for p in included]
    kept = set(keep)
    usable = [src for src in sources if src.get("folders") or src.get("paths")]
    produced = [str(p) for src in usable for p in src.get("files", [])]
    from_sources = set(produced)
    extra = [p for p in keep if p not in from_sources]  # (opened some other way)
    left_out = [p for p in produced if p not in kept]
    if not usable or len(left_out) > max(50, len(keep)):
        # files chosen one by one - or only a few of a folder's files in the figure: list them
        why = ("files chosen one by one" if not usable else
               f"{len(keep)} of the folders' {len(produced)} files were in the figure")
        plain = "".join(f", {k}={v!r}" for k, v in load_kw.items() if k != "every")  # (already the files)
        return _files_list([str(Path(p).absolute()) for p in keep], plain, why)
    lines = []
    for k, src in enumerate(usable):
        if src.get("folders"):
            folders = [str(Path(f).absolute()) for f in src["folders"]]
            what = _lit(folders[0]) if len(folders) == 1 else _list(folders)
            rec = ", recursive=True" if src.get("recursive") else ""
            n = len(src.get("files", []))
            note = f"  # {n} file{'s' * (n != 1)} when exported"
            lines.append(f"s = nv.open({what}{rec}{kw}){note}" if k == 0 else f"s.add({what}{rec}{add_kw}){note}")
        else:
            paths = [str(Path(p).absolute()) for p in src.get("paths", [])]
            if len(paths) > 3:
                lines += _files_list(paths, kw if k == 0 else None, "files chosen one by one")
                if k and add_kw:
                    lines[-1] = f"s.add(FILES{add_kw})"
            else:
                what = _list(paths)
                note = "  # chosen one by one"
                lines.append(f"s = nv.open({what}{kw}){note}" if k == 0 else f"s.add({what}{add_kw}){note}")
    if extra:
        lines.append(f"s.add({_list(str(Path(p).absolute()) for p in extra)}, every=1)")
    if every and every > 1:
        lines.insert(0, f"# QUICK LOOK: only every {every}th file (as in the viewer) - remove every={every} for all files")
    if left_out:
        folders = [Path(f) for src in usable for f in src.get("folders", [])]

        def short(p):
            for f in folders:
                try:
                    return Path(p).relative_to(f).as_posix()
                except ValueError:
                    continue
            return str(Path(p).absolute())
        lines.append("s.drop([  # closed or unticked in the viewer")
        lines += [f"    {_lit(short(p))}," for p in left_out]
        lines.append("])")
    return lines


def _files_list(paths: list[str], kw: str | None, why: str) -> list[str]:
    """FILES = [...] and nv.open(FILES) (kw None: s.add(FILES))."""
    lines = [f"FILES = [  # {why}"]
    lines += [f"    {_lit(p)}," for p in paths]
    lines.append("]")
    lines.append(f"s = nv.open(FILES{kw})" if kw is not None else "s.add(FILES)")
    return lines


def api_script(sources: list[dict], loaded: list[Path], included: list[Path], variables: list[Variable],
               options: dict, size_cm: tuple | None, load_kw: dict, figure_name: str = "") -> str:
    from .render import PlotOptions
    defaults = asdict(PlotOptions())
    opts = {k: v for k, v in options.items() if k != "layout" and k in defaults and v != defaults[k]}
    layout = options.get("layout") or {}
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    L = []
    add = L.append
    add('"""NPY Viewer script' + (f": {figure_name}" if figure_name else ""))
    add("")
    add(f"Exported {stamp} from NPY Viewer {__version__}: the files as they were opened, the plot setup and the")
    add("figure. It uses npyviewer (parallel loading and computing, your user functions) - change anything:")
    add("results are NumPy arrays (s[\"name\"], s.groups(...), s.per_file(...)), the figure is matplotlib.")
    add("")
    add("Run with the viewer's Python, e.g.  uv run --project C:\\tools\\npyviewer python this_script.py")
    add("(Help -> Using NPY Viewer from Python scripts)")
    add('"""')
    add("")
    add("import matplotlib.pyplot as plt")
    add("import numpy as np")
    add("")
    add("import npyviewer as nv")
    add("")
    if layout:
        add("LAYOUT = " + pprint.pformat(layout, width=100, sort_dicts=False).replace("\n", "\n" + " " * 9))
        add("")
    add("OPTIONS = " + (pprint.pformat(opts, width=100, sort_dicts=False).replace("\n", "\n" + " " * 10) if opts else "{}"))
    add("")
    add("")
    add('if __name__ == "__main__":  # needed: the helper processes start this script again')
    body = []
    body.append("# ---- the files")
    body += _loading_code(sources, loaded, included, load_kw)
    body.append("")
    body.append("# ---- the plot setup (Plot setup in the viewer; expressions use the variables above them)")
    for var in variables:
        opt = _options_code(var)
        body.append(f"s.define({var.name!r}, {_definition(var)}" + (f", {opt}" if opt else "") + ")")
    body.append("")
    body.append("# ---- results as NumPy, e.g.")
    for var in variables[:6]:
        body.append(f"# {var.name} = s[{var.name!r}]")
    body.append("")
    body.append("# ---- the figure (plain matplotlib: change it, add to it)")
    args = ["options=OPTIONS"]
    if layout:
        args.append("layout=LAYOUT")
    if size_cm:
        args.append(f"size_cm=({size_cm[0]:.1f}, {size_cm[1]:.1f})")
    args.append("fig=plt.figure()")
    body.append(f"fig = s.figure({', '.join(args)})")
    body.append('# fig.savefig("figure.png", dpi=200)')
    body.append("plt.show()")
    L += ["    " + b if b else "" for b in body]
    return "\n".join(L) + "\n"

