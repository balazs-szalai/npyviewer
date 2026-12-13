"""NPY Viewer - a GUI for inspecting NumPy .npy / .npz files, and the same machinery from Python.

    import npyviewer as nv
    s = nv.open("D:/data/run*", recursive=True)   # see npyviewer.api
"""

__version__ = "0.1.0"

_API = ("Session", "open", "find_files", "load_files", "compute", "make_variables", "parse_path",
        "start_helpers", "stop_helpers", "use_user_functions", "saved_figures", "saved_figure",
        "draw_figure", "LoadError", "VariableError")


def __getattr__(name):  # the scripting API, imported on first use (the window does not need it)
    if name in _API:
        from . import api
        return getattr(api, name)
    if name in ("Variable",):
        from .plotspec import Variable
        return Variable
    if name in ("Dataset",):
        from .datasets import Dataset
        return Dataset
    raise AttributeError(f"module 'npyviewer' has no attribute {name!r}")


def __dir__():
    return sorted(list(globals()) + list(_API) + ["Variable", "Dataset"])
