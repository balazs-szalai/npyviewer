"""Application entry point."""

import os
import sys
import traceback
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication, QMessageBox

from .main_window import MainWindow


def _excepthook(exc_type, exc, tb):
    # When started via the .exe launcher there is no console, so unexpected
    # errors would vanish silently. Show them in a dialog instead.
    text = "".join(traceback.format_exception(exc_type, exc, tb))
    if sys.__stderr__ is not None:
        print(text, file=sys.__stderr__)
    QMessageBox.critical(None, "NPY Viewer - unexpected error", text)


RESOURCES = Path(__file__).parent / "resources"


def _windows_taskbar_identity() -> None:
    """Own taskbar button with our icon (otherwise Windows groups it under python)."""
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("npyviewer.NPYViewer")
        except Exception:  # noqa: BLE001 - cosmetic only
            pass


def _signal_ready() -> None:
    """Tell the launcher (launcher/launch.ps1) that the window is open.

    The launcher cannot see our window itself: .venv\\Scripts\\pythonw.exe only
    starts the real interpreter as a child process. So it passes a file path in
    NPYVIEWER_READY_FILE and closes its startup window when the file appears.
    """
    path = os.environ.pop("NPYVIEWER_READY_FILE", None)
    if path:
        try:
            Path(path).write_text("ready")
        except OSError:
            pass


def main(argv=None) -> int:
    argv = list(sys.argv if argv is None else argv)
    _windows_taskbar_identity()
    # Background threads (drawing, computing) hand Python's lock to the window more often:
    # the window reacts within ~2 ms instead of ~5 ms while they work
    sys.setswitchinterval(0.002)
    app = QApplication.instance() or QApplication(argv)
    app.setOrganizationName("npyviewer")
    app.setApplicationName("NPY Viewer")
    icon_file = RESOURCES / ("npyviewer.ico" if sys.platform == "win32" else "icon.png")
    if icon_file.exists():
        app.setWindowIcon(QIcon(str(icon_file)))
    sys.excepthook = _excepthook

    win = MainWindow()
    win.show()
    QTimer.singleShot(0, _signal_ready)
    note = os.environ.pop("NPYVIEWER_UPDATE_NOTE", "")  # set by the launcher after an update
    if note:
        win.statusBar().showMessage(note, 15000)

    files = [a for a in argv[1:] if not a.startswith("-")]
    if files:
        win.open_files(files)

    code = app.exec()
    from . import rasterize
    rasterize.shutdown()  # helper processes for drawing very many lines
    from . import procpool
    procpool.shutdown()  # helper processes for computing
    try:
        from .widgets import remote_canvas
        remote_canvas.POOL.close()  # the figure processes
    except Exception:  # noqa: BLE001
        pass
    # end now: a computation still running in a thread must not keep the (invisible)
    # program alive until it is done. Settings are written first.
    from PySide6.QtCore import QSettings
    QSettings().sync()
    from . import shm
    shm.cleanup()
    for stream in (sys.stdout, sys.stderr):
        if stream is not None:
            stream.flush()
    os._exit(code)
