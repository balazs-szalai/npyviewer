"""Persistent user settings (stored by Qt in the registry on Windows)."""

from dataclasses import asdict, dataclass, fields

from PySide6.QtCore import QSettings

from .loader import LoadOptions


@dataclass
class Settings:
    allow_pickle: bool = False      # load pickled Python objects (dicts etc.)
    ask_on_pickle: bool = True      # if not allowed, ask instead of failing
    mmap: bool = False              # memory-map plain arrays (big files)
    encoding: str = "ASCII"         # pickle encoding; "latin1" for Python 2 files
    max_children: int = 1000        # max items shown per container in the tree
    float_precision: int = 6        # significant digits in tables / info
    remember_plot: bool = True      # restore the plot setup on next start
    load_threads: int = 8           # files loaded at the same time (1 = one after another)
    cores: int = 0                  # cores for computing: threads and helper processes (0 = auto: all but one)
    figure_processes: int = 4       # processes with matplotlib: separate figures in parallel, images of big plots
    lazy_compute: bool = True       # compute only the variables the figure uses (and what they need)
    keep_intermediates: bool = False  # keep results only used to compute others (False: drop them, saves memory)
    memory_limit_gb: float = 0.0    # large arrays beyond this go to files in spill_folder (0: no limit)
    spill_folder: str = ""          # "" = the system's temporary folder
    remote_figures: bool = True     # draw figures in a process of their own (the window never waits for matplotlib)
    script_progress: bool = True    # Python scripts (npyviewer.open & co.): progress bars for loading / computing

    def threads(self) -> int:
        """Threads computing the variables (as many as cores)."""
        from .procpool import auto_size
        return max(1, auto_size() if self.cores <= 0 else self.cores)

    def processes(self) -> int:
        """Helper processes for per-file Python work (as many as cores; 1 core: none)."""
        n = self.threads()
        return n if n > 1 else 0

    def figure_workers(self) -> int:
        """Processes with matplotlib (each needs a few hundred MB): figure processes for
        separate figures, and helpers drawing images of heatmaps / very many lines."""
        return max(1, int(self.figure_processes or 1))

    @classmethod
    def load(cls) -> "Settings":
        qs = QSettings()
        values = {}
        for f in fields(cls):
            default = f.default
            values[f.name] = qs.value(f.name, default, type=type(default))
        if not qs.contains("cores") and qs.contains("compute_processes"):  # (the former two settings)
            old = qs.value("compute_processes", -1, type=int)
            values["cores"] = old if old > 0 else 0
        return cls(**values)

    def save(self) -> None:
        qs = QSettings()
        for key, value in asdict(self).items():
            qs.setValue(key, value)

    def load_options(self, allow_pickle: bool | None = None) -> LoadOptions:
        return LoadOptions(
            allow_pickle=self.allow_pickle if allow_pickle is None else allow_pickle,
            mmap=self.mmap,
            encoding=self.encoding,
        )
