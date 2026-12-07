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
    compute_threads: int = 0        # threads computing variables (0 = all cores)

    @classmethod
    def load(cls) -> "Settings":
        qs = QSettings()
        values = {}
        for f in fields(cls):
            default = f.default
            values[f.name] = qs.value(f.name, default, type=type(default))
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
