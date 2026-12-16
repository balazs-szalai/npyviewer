"""NPY Viewer from Python scripts: the viewer's loading, stacking, expressions and figures,
without the window.

Two layers:

* ``Session`` (``npyviewer.open(...)``): files + variables, like the viewer's plot setup::

      import npyviewer as nv

      if __name__ == "__main__":          # needed: helper processes start this script again
          s = nv.open(r"D:/data/run*", recursive=True)     # parallel loading, stacked arrays
          s.define(r="file: resonance / r", T="file: T", g="folder")
          s.define("Z", "fstack(r, by=g)")
          Z = s["Z"]                      # NumPy (here: one 2-D array per group -> s.groups)
          fig = s.figure("My saved figure")   # a figure saved in the viewer, as matplotlib
          fig.axes[0].axvline(5)
          fig.savefig("out.pdf")

* building blocks, each usable alone: ``find_files``, ``load_files``, ``compute``,
  ``make_variables``, ``start_helpers`` / ``stop_helpers``, ``use_user_functions``,
  ``saved_figures`` / ``saved_figure``, ``draw_figure`` - and the viewer's own modules
  (``npyviewer.render``, ``npyviewer.evaluation``, ...).

Expressions are the viewer's: numpy names, fmean / fstack / fgroup / gparam & co., the file
names (file_path, folder, file_name, path_parts) and your user functions
(Tools -> User functions in the viewer; loaded automatically).
"""

from __future__ import annotations

import glob as _glob
import os
import re
import warnings
from dataclasses import fields, replace
from pathlib import Path

import numpy as np

from .datasets import Dataset, consolidate, natural_key, numpy_files_in
from .plotspec import Variable

__all__ = ["Session", "open", "set_progress", "set_memory_limit", "find_files", "load_files", "compute", "make_variables", "parse_path",
           "start_helpers", "stop_helpers", "use_user_functions", "saved_figures", "saved_figure",
           "draw_figure", "LoadError", "VariableError"]

# "lines" / "auto": lines, a heatmap for one 2-D array; "line": always lines; "heatmap": always a heatmap
STYLES = {"lines": "lines", "auto": "lines", "line": "line", "lines only": "line", "heatmap": "heatmap",
          "heatmap_proj": "heatmap_proj", "projections": "heatmap_proj",
          "heatmap + projections": "heatmap_proj", "vlines": "vlines", "hlines": "hlines",
          "vertical lines": "vlines", "horizontal lines": "hlines"}
ROLES = {"x": "x", "y": "y", "f": "f", "file value": "f", "none": "none", None: "none"}


class LoadError(RuntimeError):
    """Files that could not be loaded (.errors: [(path, message)])."""

    def __init__(self, errors):
        self.errors = list(errors)
        lines = [f"{p}: {m}" for p, m in self.errors[:10]]
        more = f"\n... and {len(self.errors) - 10} more" if len(self.errors) > 10 else ""
        super().__init__(f"{len(self.errors)} file(s) could not be loaded:\n" + "\n".join(lines) + more)


class VariableError(RuntimeError):
    """A variable that failed for some files (.errors: {file label: Exception})."""

    def __init__(self, name, errors, total):
        self.name, self.errors = name, dict(errors)
        first_label, first = next(iter(self.errors.items()))
        super().__init__(f"{name}: failed for {len(self.errors)} of {total} files, e.g. {first_label}: "
                         f"{type(first).__name__}: {first}  (s.per_file({name!r}) gives the values with the errors)")


# ------------------------------------------------------------------ progress
_PROGRESS: bool | None = None  # set_progress(); None: the viewer's setting


def set_progress(on: bool | None) -> None:
    """Progress bars for loading, computing and drawing on or off for this script (None: the
    viewer's setting Settings -> Progress bars in Python scripts)."""
    global _PROGRESS
    _PROGRESS = on


def _progress_on(explicit: bool | None) -> bool:
    if explicit is not None:
        return bool(explicit)
    if _PROGRESS is not None:
        return _PROGRESS
    st = _settings()
    return bool(getattr(st, "script_progress", True)) if st is not None else True


class _Bar:
    """A text progress bar on stderr (works in terminals and notebooks):
    Loading files   [##########----------]  1520 / 3000   1.2 s"""

    def __init__(self, what: str, on: bool = True, total: int | None = None):
        import time
        self.what, self.on, self.total = what, on, total
        self.t0 = self._last = time.perf_counter()
        self._shown = -1
        self._printed = False

    def _line(self, done, total, final=False) -> str:
        import time
        dt = time.perf_counter() - self.t0
        if total:
            frac = min(1.0, done / total)
            bar = "#" * int(round(20 * frac)) + "-" * (20 - int(round(20 * frac)))
            return f"{self.what:<18}[{bar}] {done:>6} / {total:<6} {dt:6.1f} s"
        return f"{self.what:<18}{'done' if final else '...':<6}{' ' * 23}{dt:6.1f} s" + (f"  ({done})" if done else "")

    def __call__(self, done=0, total=None) -> None:
        import sys
        import time
        if not self.on:
            return
        total = total if total is not None else self.total
        now = time.perf_counter()
        if done == self._shown or (now - self._last < 0.2 and not (total and done >= total)):
            return
        if not self._printed and now - self.t0 < 0.3:
            return  # (quick steps: no bar)
        self._shown, self._last = done, now
        sys.stderr.write("\r" + self._line(done, total))
        sys.stderr.flush()
        self._printed = True

    def finish(self, done=None, note: str = "") -> None:
        import sys
        import time
        if not self.on:
            return
        if not self._printed and time.perf_counter() - self.t0 < 0.5:
            return
        total = self.total
        line = self._line(done if done is not None else (total or 0), total, final=True)
        sys.stderr.write("\r" + line + (f"  {note}" if note else "") + "\n")
        sys.stderr.flush()


# ------------------------------------------------------------------ setup
def _qt_names() -> None:
    """The viewer's settings (saved figures, defaults) - without starting Qt."""
    try:
        from PySide6.QtCore import QCoreApplication
        if not QCoreApplication.organizationName():
            QCoreApplication.setOrganizationName("npyviewer")
        if not QCoreApplication.applicationName():
            QCoreApplication.setApplicationName("NPY Viewer")
    except ImportError:
        pass


def _settings():
    _qt_names()
    try:
        from .settings import Settings
        return Settings.load()
    except Exception:  # noqa: BLE001 - defaults then
        return None


def _in_helper() -> bool:
    import multiprocessing as mp
    return mp.parent_process() is not None


def start_helpers(n: int | None = None, wait: float = 60.0, progress: bool | None = None):
    """Start the helper processes (per-file Python work, loading many files) - n: how many
    (None: the viewer's setting, normally all cores but one; 0: none). Waits until they are up."""
    import time

    from . import procpool
    if _in_helper():
        raise RuntimeError(
            "npyviewer started helper processes from inside a helper process: the script runs again in "
            "every helper. Put the script's work under   if __name__ == \"__main__\":")
    if n is None:
        st = _settings()
        n = st.processes() if st is not None else procpool.auto_size()
    pool = procpool.configure(int(n))
    if pool is None:
        return None
    end = time.perf_counter() + wait
    bar = _Bar("Helper processes", _progress_on(progress), pool.size)
    while pool.ready < pool.size and time.perf_counter() < end:
        bar(pool.ready)
        time.sleep(0.05)
    bar.finish(pool.ready)
    if pool.ready == 0:
        warnings.warn("npyviewer: the helper processes did not start (is the script's work under "
                      "if __name__ == \"__main__\": ?) - continuing without them", stacklevel=2)
    return pool


def set_memory_limit(gb: float | None, folder: str | None = None) -> None:
    """Large arrays beyond `gb` (loaded data, results) are kept in files in `folder` (a fast
    SSD; default: the system's temporary folder) instead of in memory - datasets larger than
    the RAM still work. 0: no limit. None: the viewer's setting (Settings -> Memory limit)."""
    from . import shm
    if gb is None:
        st = _settings()
        gb = st.memory_limit_gb if st is not None else 0.0
        folder = folder or (st.spill_folder if st is not None else "") or None
    shm.configure_spill(float(gb) * 1e9, folder)


def stop_helpers() -> None:
    from . import procpool
    procpool.shutdown()


def use_user_functions(path=None) -> dict:
    """Make your user functions (the viewer's Tools -> User functions file, or `path`) available
    in expressions. Returns the names defined."""
    import hashlib

    from . import expressions, userscript
    if path is None:
        names, version, error = userscript.load()
        if error:
            raise RuntimeError(f"user functions: {error}")
        source = userscript.read_text()
    else:
        source = Path(path).read_text(encoding="utf-8")
        names = userscript.run(source)
        version = hashlib.sha1(source.encode("utf-8")).hexdigest()[:12]
    expressions.set_user_namespace(names, version, source=source)
    return names


# ------------------------------------------------------------------ files
def find_files(where, recursive: bool = False, progress: bool | None = None, every: int = 1) -> list[Path]:
    """.npy / .npz files: a folder, a glob pattern ('D:/data/run*/*.npy', '**' with recursive),
    a file, or a list of these. Naturally sorted (f2 before f10). every=n: only every n-th
    file (a quick look, like File -> Quick look in the viewer)."""
    from .datasets import scan_folders
    items = [where] if isinstance(where, (str, os.PathLike)) else list(where)
    out: list[Path] = []
    bar = _Bar("Finding files", _progress_on(progress))

    def folder_files(p):
        if not recursive:
            return numpy_files_in(p)
        return scan_folders([p], progress=lambda n, _w: bar(len(out) + n))
    for item in items:
        text = str(item)
        if any(c in text for c in "*?["):
            for m in sorted(_glob.glob(text, recursive=recursive), key=lambda t: natural_key(Path(t))):
                p = Path(m)
                if p.is_dir():
                    out += folder_files(p)
                elif p.suffix.lower() in (".npy", ".npz"):
                    out.append(p)
        else:
            p = Path(text)
            if p.is_dir():
                out += folder_files(p)
            elif p.exists():
                out.append(p)
            else:
                raise FileNotFoundError(text)
    out = list(dict.fromkeys(out))
    if every and every > 1:
        out = out[::int(every)]
    bar.finish(len(out), f"{len(out)} files" + (f" (1 in {int(every)})" if every and every > 1 else ""))
    return out


def load_files(paths, *, allow_pickle: bool | None = None, mmap: bool | None = None, encoding: str | None = None,
               threads: int | None = None, stack: bool = True, errors: str = "raise", progress: bool | None = None
               ) -> list[Dataset]:
    """Load files in parallel (in the helper processes when they run and it pays off, straight
    into shared-memory stacks; else in threads). Returns Dataset objects (.path, .label,
    .data = the file's content). stack: arrange same-shaped arrays of the files as stacked
    arrays (fast expressions). errors: "raise" (LoadError), "warn" or "ignore" (left out).
    Defaults of allow_pickle / mmap / encoding / threads: the viewer's settings."""
    from . import procload
    from .loader import LoadOptions
    from .loader import load_many as load_threads
    st = _settings()
    opts = LoadOptions(
        allow_pickle=bool(st.allow_pickle if (allow_pickle is None and st is not None) else allow_pickle),
        mmap=bool(st.mmap if (mmap is None and st is not None) else mmap),
        encoding=(encoding or (st.encoding if st is not None else "ASCII")))
    threads = threads or (st.load_threads if st is not None else 8)
    paths = [Path(p) for p in paths]
    on = _progress_on(progress)
    bar = _Bar("Loading files", on, len(paths))
    if procload.worth_it(len(paths), opts):
        batch = procload.load_many(paths, opts, on_progress=bar)
    else:
        batch = load_threads(paths, opts, threads, on_progress=bar)
    bar.finish(len(paths) - len(batch.errors) - len(batch.need_pickle))
    problems = [(paths[i], msg) for i, msg in batch.errors]
    problems += [(paths[i], "contains pickled Python objects - load with allow_pickle=True") for i in batch.need_pickle]
    if problems and errors == "raise":
        raise LoadError(sorted(problems, key=lambda e: str(e[0])))
    if problems and errors == "warn":
        warnings.warn(str(LoadError(problems)), stacklevel=2)
    out = [Dataset(r.path, r.data, r.size_bytes, pickled=r.used_pickle) for r in batch.results if r is not None]
    batch = None
    if stack and len(out) > 1:
        stacking = _Bar("Arranging stacks", on)
        consolidate(out, workers=max(1, min(4, threads)), progress=stacking)
        stacking.finish()
    return out


# ------------------------------------------------------------------ variables
def parse_path(text) -> tuple:
    """'resonance / r / [0]' (as the viewer shows it, optionally after 'file:') -> ('resonance', 'r', 0)."""
    if isinstance(text, (tuple, list)):
        return tuple(text)
    text = str(text).strip()
    if text.lower().startswith("file:"):
        text = text[5:]
    out = []
    for part in [p.strip() for p in text.split("/") if p.strip()]:
        m = re.fullmatch(r"\[(.*)\]", part)
        if m:
            inner = [x.strip() for x in m.group(1).split(",") if x.strip()]
            nums = [int(x) for x in inner]
            out.append(nums[0] if len(nums) == 1 else tuple(nums))
        else:
            out.append(part)
    return tuple(out)


def _variable(name: str, definition, **opts) -> Variable:
    if isinstance(definition, Variable):
        return replace(definition, name=name)
    if isinstance(definition, (tuple, list)) or (isinstance(definition, str) and
                                                 definition.strip().lower().startswith("file:")):
        var = Variable(name=name, path=parse_path(definition))
    else:
        var = Variable(name=name, expr=str(definition))
    return _set_options(var, **opts)


def _set_options(var: Variable, role=None, subplot=None, axis=None, style=None, heat_y=None, split=None,
                 only=None, row=None, col=None, compute=None, remember=None, params=None, label=None,
                 layer=None) -> Variable:
    if role is not None:
        if role not in ROLES:
            raise ValueError(f"role: one of 'x', 'y', 'file value', 'none' (not {role!r})")
        var.role = ROLES[role]
    if subplot is not None:  # a layout subplot name, or several ("a,b" / ["a", "b"]) for an X
        var.cell = ",".join(subplot) if isinstance(subplot, (list, tuple)) else str(subplot)
    if axis is not None:
        var.axis = "right" if axis == "right" else "left"
    if style is not None:
        key = str(style).lower()
        if key not in STYLES:
            raise ValueError(f"style: one of {sorted(set(STYLES))} (not {style!r})")
        var.display = STYLES[key]
    for attr, value in (("heat_y", heat_y), ("split", split), ("only", only), ("row", row), ("col", col),
                        ("compute", compute), ("remember", remember), ("params", params), ("label", label),
                        ("layer", None if layer is None else int(layer))):
        if value is not None:
            setattr(var, attr, value)
    return var


def make_variables(definitions: dict) -> list[Variable]:
    """{name: definition} -> Variables (definition: an expression, 'file: a / b', a path tuple,
    or a Variable). Order matters: expressions can use the variables before them."""
    return [_variable(n, d) for n, d in definitions.items()]


def compute(variables, files, *, threads: int | None = None, evaluator=None):
    """Compute variables (list of Variable, or {name: definition}) for the files; returns the
    finished evaluation.Job (job.values(file) -> {name: value}, job.column(name) -> stacked)."""
    from .evaluation import Evaluator
    if isinstance(variables, dict):
        variables = make_variables(variables)
    ev = evaluator or Evaluator(threads or 0)
    return ev.compute(list(variables), list(files))


# ------------------------------------------------------------------ saved figures
def saved_figures() -> list[str]:
    """Names of the figures saved in the viewer (Figures -> Save figure...)."""
    _qt_names()
    from .figures import FigureStore
    return FigureStore().names()


def saved_figure(name: str) -> tuple[list[Variable], dict]:
    """(variables, options) of a saved figure - or of a .npyfig.json file."""
    from .figures import import_file, variables_of
    from .plotspec import convert_old_aggregates
    if str(name).endswith(".json") and Path(name).exists():
        _, entry = import_file(name)
    else:
        _qt_names()
        from .figures import FigureStore
        entry = FigureStore().get(name)
        if entry is None:
            raise KeyError(f"no saved figure {name!r} (saved: {', '.join(saved_figures()) or 'none'})")
    return convert_old_aggregates(variables_of(entry)), dict(entry.get("options", {}))


def _plot_options(base: dict | None, options: dict | None, layout: dict | None, kw: dict):
    from .render import PlotOptions
    names = {f.name for f in fields(PlotOptions)}
    values = {k: v for k, v in (base or {}).items() if k in names}
    for src in (options or {}, kw):
        for k, v in src.items():
            if k not in names:
                raise TypeError(f"unknown figure option {k!r} (options: {', '.join(sorted(names))})")
            values[k] = v
    if layout is not None:
        values["layout"] = layout
    return PlotOptions(**values)


def draw_figure(variables, results, *, options=None, layout=None, size_cm=None, dpi: float = 100,
                fig=None, **option_kw):
    """Draw like the viewer: variables (with roles), results [(file label, {name: value})] ->
    a matplotlib Figure (not shown; fig.savefig(...), or pass fig=plt.figure() to show it).

    options: figure options as in the viewer (PlotOptions fields: grid, legend, logx, logy,
    cmap, robust, page, page_w, page_h, text_size, spacing, avoid_overlaps, ...), also as
    keywords. layout: a free layout {"grid": "a b / c c", "subplots": {...}, "repeat": {...}}.
    size_cm: (width, height); default: the options' page size, else 16 x 10 cm."""
    from matplotlib.backends.backend_agg import RendererAgg
    from matplotlib.figure import Figure

    from . import textfit
    from .render import AUTO_PAGE, page_size_cm, render
    opts = options if hasattr(options, "avoid_overlaps") else _plot_options(None, options, layout, option_kw)
    if hasattr(options, "avoid_overlaps") and (layout is not None or option_kw):
        opts = replace(opts, **({"layout": layout} if layout is not None else {}), **option_kw)
    size = size_cm or page_size_cm(opts) or (16.0, 10.0)
    if fig is None:
        fig = Figure(figsize=(size[0] / 2.54, size[1] / 2.54), dpi=dpi, layout="constrained")
    else:
        if size_cm or page_size_cm(opts):
            fig.set_size_inches(size[0] / 2.54, size[1] / 2.54)
        fig.set_layout_engine("constrained")
    render(fig, list(variables), results, opts)
    fig._npyviewer_fixes = []
    if opts.avoid_overlaps and results:
        def draw(_prev, light=True):
            r = RendererAgg(int(round(fig.bbox.width)), int(round(fig.bbox.height)), fig.dpi)
            fig.draw(r)
            return r
        start = max(fig.get_size_inches())

        def grow():
            wi, hi = fig.get_size_inches()
            if max(wi, hi) > 4 * start:
                return False
            fig.set_size_inches(wi * 1.2, hi * 1.2, forward=False)
            return True
        fixes, _left, _r = textfit.fix(fig, draw, grow=grow if opts.page == AUTO_PAGE else None)
        fig._npyviewer_fixes = fixes
    return fig


# ------------------------------------------------------------------ the session
class Session:
    """Loaded files and variables (like the viewer's file list and plot setup).

    s = Session(files_or_folders, recursive=False, allow_pickle=None, ...)
    s.define("y", "file: data / y");  s.define(T="file: T", ym="fmean(y, by=T)")
    s["ym"]            the result (raises VariableError if it failed for a file)
    s.per_file("y")    one value per file (Exceptions where it failed)
    s.groups("ym", "T")  {T value: value}
    s.figure(...)      matplotlib Figure, like the viewer draws it

    Results are computed when asked for, in parallel (threads + helper processes), and
    kept: defining another variable computes only what is new.
    """

    def __init__(self, files=None, *, recursive: bool = False, allow_pickle: bool | None = None,
                 mmap: bool | None = None, encoding: str | None = None, threads: int | None = None,
                 processes: int | None = None, user_functions: bool = True, errors: str = "raise",
                 progress: bool | None = None, keep_intermediates: bool | None = None, every: int = 1,
                 memory_limit: float | None = None, spill_folder: str | None = None):
        from .evaluation import Evaluator
        if _in_helper():
            raise RuntimeError("npyviewer.open() ran inside a helper process: put the script's work under "
                               "if __name__ == \"__main__\":")
        st = _settings()
        self._load_kw = dict(allow_pickle=allow_pickle, mmap=mmap, encoding=encoding, threads=None,
                             errors=errors, progress=progress)
        self.progress = progress  # None: the setting (set_progress / the viewer's Settings)
        self.every = max(1, int(every or 1))  # quick look: every n-th file of what is opened
        set_memory_limit(memory_limit, spill_folder)  # (None: the viewer's setting)
        # False (default: the viewer's setting): results held only while you hold them (less memory)
        self.keep_intermediates = bool(st.keep_intermediates if keep_intermediates is None and st is not None
                                       else keep_intermediates)
        self.evaluator = Evaluator(threads if threads is not None else (st.threads() if st is not None else 0))
        if processes != 0:
            start_helpers(processes, progress=progress)
        if user_functions:
            try:
                use_user_functions()
            except Exception as e:  # noqa: BLE001 - the rest works without them
                warnings.warn(f"npyviewer: user functions not loaded: {e}", stacklevel=2)
        self.files: list[Dataset] = []
        self.variables: list[Variable] = []
        self.options: dict = {}   # figure options (e.g. from use_figure)
        if files is not None:
            self.add(files, recursive=recursive)

    # ---- files
    def add(self, files, recursive: bool = False, every: int | None = None) -> "Session":
        """Load more files (folders, globs, paths, or Dataset objects); every=n: only every
        n-th (default: the session's)."""
        items = list(files) if isinstance(files, (list, tuple)) else [files]
        ready = [f for f in items if isinstance(f, Dataset)]
        paths = find_files([f for f in items if not isinstance(f, Dataset)], recursive=recursive,
                           progress=self.progress, every=self.every if every is None else every) if (
            len(ready) < len(items)) else []
        loaded = load_files(paths, **self._load_kw) if paths else []
        self.files = self.files + ready + loaded
        if self.files:
            from .datasets import unique_labels
            for ds, label in zip(self.files, unique_labels([d.path for d in self.files])):
                ds.label_override = label if label != ds.path.stem else ""
        if loaded and len(self.files) > len(loaded):
            consolidate(self.files)  # (stacks over all files)
        return self

    def drop(self, *files) -> "Session":
        """Leave files out: paths, labels (as the viewer shows them) or path endings like
        'run3/f12.npy' (unticked / closed in the viewer)."""
        wanted = [str(f).replace("\\", "/") for group in files
                  for f in (group if isinstance(group, (list, tuple, set)) else [group])]
        absolute = {str(Path(w).resolve()).replace("\\", "/").lower() for w in wanted if Path(w).is_absolute()}
        relative = [w.lower().lstrip("./") for w in wanted if not Path(w).is_absolute()]

        def hit(ds):
            full = str(ds.path).replace("\\", "/").lower()
            if absolute and str(Path(ds.path).resolve()).replace("\\", "/").lower() in absolute:
                return True
            return any(full.endswith("/" + r) or ds.label.lower() == r for r in relative)
        before = len(self.files)
        self.files = [d for d in self.files if not hit(d)]
        if len(self.files) == before and wanted:
            warnings.warn(f"npyviewer: drop(): none of these files is loaded: {wanted[:3]}", stacklevel=2)
        return self

    def __len__(self) -> int:
        return len(self.files)

    @property
    def paths(self) -> list[Path]:
        return [d.path for d in self.files]

    @property
    def labels(self) -> list[str]:
        return [d.label for d in self.files]

    def data(self, i: int = 0):
        """The content of file i (as loaded)."""
        return self.files[i].data

    # ---- variables
    def define(self, name: str | None = None, definition=None, /, **kw) -> "Session":
        """Add or change variables:
            s.define("Z", "fstack(r, by=g)", role="y", subplot="a", heat_y="T")
            s.define(r="file: resonance / r", T="file: T")      (several at once)
        definition: an expression, 'file: a / b / [0]' (an item of the files), or a path tuple.
        Options (as in the plot setup): role ('x', 'y', 'file value'), subplot (layout name;
        for an X also a list), axis ('left' / 'right'), style ('lines' = automatic: a heatmap for
        one 2-D array; 'line' = always lines; 'heatmap' = always a heatmap; 'heatmap_proj',
        'vlines', 'hlines'), heat_y, row, col, compute, remember, label (legend text,
        e.g. "mean, f1 = {f1:g}"; "-": not in the legend), layer (drawing order in the subplot:
        higher on top)."""
        option_names = {"role", "subplot", "axis", "style", "heat_y", "split", "only", "row", "col",
                        "compute", "remember", "params", "label", "layer"}
        opts = {k: kw.pop(k) for k in list(kw) if k in option_names}
        new = []
        if name is not None:
            if definition is None:
                raise TypeError("define(name, definition): the definition is missing")
            new.append(_variable(name, definition, **opts))
        elif opts and not kw:
            raise TypeError("define(): options without a variable")
        new += [_variable(n, d, **opts) for n, d in kw.items()]
        for var in new:
            old = next((k for k, v in enumerate(self.variables) if v.name == var.name), None)
            if old is None:
                self.variables.append(var)
            else:  # a new definition: the variable keeps its place, role & co. (unless given)
                self.variables[old] = _set_options(replace(self.variables[old], path=var.path, expr=var.expr), **opts)
        return self

    def set(self, name: str, **opts) -> "Session":
        """Change the options of a variable (role, subplot, style, ...)."""
        _set_options(self.variable(name), **opts)
        return self

    def variable(self, name: str) -> Variable:
        for v in self.variables:
            if v.name == name:
                return v
        raise KeyError(f"no variable {name!r} (defined: {', '.join(self.names) or 'none'})")

    @property
    def names(self) -> list[str]:
        return [v.name for v in self.variables]

    def remove(self, *names: str) -> "Session":
        self.variables = [v for v in self.variables if v.name not in names]
        return self

    def use_figure(self, name: str, replace_variables: bool = True) -> "Session":
        """Take the variables and figure options of a figure saved in the viewer (or a
        .npyfig.json file)."""
        variables, options = saved_figure(name)
        if replace_variables:
            self.variables = variables
        else:
            have = set(self.names)
            self.variables += [v for v in variables if v.name not in have]
        self.options = options
        return self

    def __repr__(self) -> str:
        return f"<npyviewer.Session: {len(self.files)} files, variables {', '.join(self.names) or '(none)'}>"

    # ---- results
    # Lazy: only what is asked for (and what it needs) is computed. Unless keep_intermediates,
    # results are held only while something holds them (an array you got, a figure): used
    # again then, otherwise freed and computed again when needed.
    def compute(self, *names: str):
        """Compute these variables (default: all); returns the evaluation.Job."""
        return self._run(self.variables, want=names or None)

    def _run(self, variables, want=None, keep=None):
        if not self.files:
            raise RuntimeError("no files loaded")
        if want is not None:
            want = set(want)
            for n in want:
                if not any(v.name == n for v in variables):
                    raise KeyError(f"no variable {n!r} (defined: {', '.join(v.name for v in variables) or 'none'})")
        keep_all = self.keep_intermediates
        job = self.evaluator.start(list(variables), self.files, want=want,
                                   keep=None if keep_all else (want if keep is None else keep))
        bar = None
        while not job.finished.wait(0.1):
            if bar is None:
                bar = _Bar("Computing", _progress_on(self.progress))
            bar(job.done, max(job.total, 1))
        if bar is not None:
            bar.total = max(job.total, 1)
            bar.finish(job.total)
        if not keep_all:
            self.evaluator.store.soften()
        return job

    def results(self, names=None, variables=None) -> list[tuple[str, dict]]:
        """[(file label, {variable: value or Exception})] - what the figure is drawn from
        (default: the variables the figure uses; others are NotComputed)."""
        from .plotspec import used_names
        variables = self.variables if variables is None else variables
        if names is None:
            names = used_names(variables, (self.options or {}).get("layout")) or {v.name for v in variables}
        job = self._run(variables, want=names)
        return [(d.label, job.values(d)) for d in self.files]

    def per_file(self, name: str) -> list:
        """One value per file (Exceptions where it failed)."""
        self.variable(name)
        job = self._run(self.variables, want={name})
        return [job.values(d)[name] for d in self.files]

    def errors(self, name: str) -> dict:
        """{file label: Exception} of the files where the variable failed."""
        return {d.label: v for d, v in zip(self.files, self.per_file(name)) if isinstance(v, Exception)}

    def __getitem__(self, name: str):
        """The result: the value itself when it is the same for all files (fmean(y), a
        constant, fstack(y) ...); else the values of all files stacked into one array
        (row k = file k) when they have one shape, else a list per file."""
        self.variable(name)
        job = self._run(self.variables, want={name})
        col = job.column(name)
        values = [job.values(d)[name] for d in self.files]
        bad = {d.label: v for d, v in zip(self.files, values) if isinstance(v, Exception)}
        if bad:
            raise VariableError(name, bad, len(self.files))
        if col is not None and col.kind == "shared":
            return col.shared
        if values and all(v is values[0] for v in values[1:]):
            return values[0]
        if col is not None and col.kind == "stack":
            return col.stack if col.pytype is None else np.asarray(col.stack)
        try:
            arrays = [np.asarray(v) for v in values]
            if arrays and all(a.shape == arrays[0].shape and a.dtype != object for a in arrays):
                return np.stack(arrays)
        except (TypeError, ValueError):
            pass
        return values

    def groups(self, name: str, by: str) -> dict:
        """{value of `by`: result} - for a variable computed per group (fmean(y, by=T),
        fstack(r, by=g), gparam ...) the group's value; else the group's files' values (stacked
        when possible). Files whose `by` is None are left out (as in the viewer)."""
        from . import fileagg
        self.variable(name)
        self.variable(by)
        job = self._run(self.variables, want={name, by})
        values = [job.values(d)[name] for d in self.files]
        keys = [job.values(d)[by] for d in self.files]
        out: dict = {}
        members: dict = {}
        for v, k in zip(values, keys):
            if k is None or isinstance(k, Exception):
                continue
            gk = fileagg.group_key(k)
            members.setdefault(gk, (k, []))[1].append(v)
        order = fileagg.groups_of([m[0] for m in members.values()])
        for gk, value, _n in order:
            vals = members[gk][1]
            key = value.item() if isinstance(value, np.ndarray) and value.size == 1 else (
                value if not isinstance(value, np.ndarray) else tuple(np.ravel(value).tolist()))
            if all(v is vals[0] for v in vals[1:]):
                out[key] = vals[0]
                continue
            try:
                arrays = [np.asarray(v) for v in vals]
                out[key] = np.stack(arrays) if all(a.shape == arrays[0].shape for a in arrays) else vals
            except (TypeError, ValueError):
                out[key] = vals
        return out

    def table(self, *names: str) -> dict:
        """{name: array with one value per file} for numbers per file (e.g. for pandas.DataFrame)."""
        names = names or tuple(v.name for v in self.variables)
        out = {"file": np.array(self.labels, dtype=object)}
        job = self._run(self.variables, want=set(names))
        for n in names:
            vals = [job.values(d)[n] for d in self.files]
            try:
                arr = np.array([np.nan if isinstance(v, Exception) or v is None else v for v in vals])
            except (TypeError, ValueError):
                continue
            if arr.ndim == 1 and arr.dtype != object:
                out[n] = arr
            elif arr.ndim == 1:
                out[n] = arr
        return out

    # ---- figures
    def figure(self, saved: str | None = None, *, options: dict | None = None, layout: dict | None = None,
               size_cm=None, dpi: float = 100, fig=None, **option_kw):
        """The figure, drawn like in the viewer -> matplotlib Figure (edit it freely, savefig).

        saved: a figure saved in the viewer (its variables and options; this session's files),
        else this session's variables with roles and its options (use_figure / options).
        options / keywords: figure options (grid, legend, logy, cmap, page, text_size, spacing,
        avoid_overlaps, ...); layout: a free layout dict. fig: draw into this figure (e.g.
        plt.figure() to show it with pyplot)."""
        from .plotspec import used_names
        if saved is not None:
            variables, base = saved_figure(saved)
        else:
            variables, base = self.variables, self.options
        opts = _plot_options(base, options, layout, option_kw)
        results = self.results(used_names(variables, opts.layout), variables)
        bar = _Bar("Drawing figure", _progress_on(self.progress))
        out = draw_figure(variables, results, options=opts, size_cm=size_cm, dpi=dpi, fig=fig)
        bar.finish(note="; ".join(getattr(out, "_npyviewer_fixes", []) or []))
        return out

    def export_script(self, path=None, saved: str | None = None, **figure_kw) -> str:
        """The figure as a standalone Python script (like Export script... in the viewer);
        written to `path` if given. Returns the code."""
        from . import export
        from .plotspec import used_names
        if saved is not None:
            variables, base = saved_figure(saved)
        else:
            variables, base = self.variables, self.options
        opts = _plot_options(base, figure_kw.pop("options", None), figure_kw.pop("layout", None), figure_kw)
        results = self.results(used_names(variables, opts.layout), variables)
        from .render import page_size_cm
        size = page_size_cm(opts) or (16.0, 10.0)
        st = _settings()
        allow = self._load_kw["allow_pickle"]
        allow = bool(st.allow_pickle if allow is None and st is not None else allow) or any(
            getattr(d, "pickled", False) for d in self.files)
        code = export.export_script(variables, self.files, results, opts, allow,
                                    encoding=self._load_kw["encoding"] or (st.encoding if st else "ASCII"),
                                    figsize=(size[0] / 2.54, size[1] / 2.54))
        if path is not None:
            Path(path).write_text(code, encoding="utf-8")
        return code

    # ---- end
    def close(self) -> None:
        """Forget the results and stop the helper processes (also done when Python exits)."""
        self.evaluator.forget()
        stop_helpers()

    def __enter__(self) -> "Session":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def open(files=None, **kw) -> Session:  # noqa: A001 - npyviewer.open(...) reads naturally
    """A Session with these files loaded (folders, globs, paths); see Session."""
    return Session(files, **kw)


def _cleanup() -> None:
    try:
        stop_helpers()
        from . import shm
        shm.cleanup()  # (the spill folder: what the system lets go of now; the rest at the next start)
    except Exception:  # noqa: BLE001
        pass


import atexit  # noqa: E402

atexit.register(_cleanup)
