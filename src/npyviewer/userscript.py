"""Your own Python code for expressions: user_functions.py (Tools -> User functions).

The file lives in your user profile (on Windows %APPDATA%\\npyviewer), so
program updates never touch it. Everything it defines without a leading
underscore - functions, imported modules (``import scipy.signal as sig``),
constants - can be used in every expression. Expressions that use it are
recomputed when the file changes.
"""

import hashlib
import os
import sys
import traceback
from pathlib import Path

TEMPLATE = '''"""Your own functions for NPY Viewer expressions.

Everything defined here without a leading underscore can be used in any
expression - functions, imported modules, constants. Examples:

    soft_clip(y, 0.5)       detrend_linear(y)       sig.welch(y, fs=1e3)[1]   (after: import scipy.signal as sig)

Packages that are not installed yet (scipy, ...): Tools -> Install Python packages.

Decorators make your functions fast for many files (they are then computed for
all files at once and spread over the threads):
    @elementwise              works point by point (like sqrt)
    @rowwise                  works along the last axis, one row per file (axis=-1)
    @rowwise(reduces=True)    like @rowwise, but returns one number per row
Without a decorator a function is called once per file - always correct.
"""
import numpy as np
from npyviewer.user import elementwise, rowwise

# import scipy.signal as sig        # after installing scipy


@elementwise
def soft_clip(x, limit):
    """tanh-shaped clipping to +-limit"""
    return limit * np.tanh(x / limit)


@rowwise
def detrend_linear(y):
    """Remove a straight line from every row (works for one file and for many)."""
    y = np.asarray(y, dtype=float)
    n = y.shape[-1]
    t = np.linspace(-1, 1, n)
    slope = (y * t).sum(axis=-1, keepdims=True) / (t * t).sum()
    return y - y.mean(axis=-1, keepdims=True) - slope * t
'''


def config_dir() -> Path:
    base = os.environ.get("APPDATA") if sys.platform == "win32" else None
    base = Path(base) if base else Path.home() / ".config"
    return base / "npyviewer"


def path() -> Path:
    return config_dir() / "user_functions.py"


def read_text() -> str:
    p = path()
    return p.read_text(encoding="utf-8") if p.exists() else TEMPLATE


def write_text(text: str) -> None:
    p = path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def run(text: str) -> dict:
    """Execute the code; returns its public names. Raises with a readable message."""
    ns: dict = {"__name__": "npyviewer_user_functions", "__file__": str(path())}
    code = compile(text, str(path()), "exec")
    exec(code, ns)  # noqa: S102 - the user's own code, run on purpose
    return {k: v for k, v in ns.items() if not k.startswith("_")}


def load() -> tuple[dict, str, str | None]:
    """(names, version, error message) of the saved file (or of the template if none)."""
    text = read_text()
    version = hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
    try:
        return run(text), version, None
    except Exception:  # noqa: BLE001 - shown to the user
        return {}, version, format_error()


def format_error() -> str:
    etype, value, tb = sys.exc_info()
    lines = traceback.format_exception(etype, value, tb)
    # keep the part about the user's file
    keep = [l for l in lines if "user_functions.py" in l or not l.startswith("  File ")]
    return "".join(keep[-12:]).strip()


def source_for_export() -> str:
    """The code for an exported script (decorators become no-ops there)."""
    text = read_text()
    return text.replace("from npyviewer.user import elementwise, rowwise",
                        "def elementwise(f): return f  # (NPY Viewer decorator, does nothing here)\n"
                        "def rowwise(f=None, **kw): return f if f is not None else (lambda g: g)")
