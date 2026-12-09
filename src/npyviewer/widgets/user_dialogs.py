"""Tools menu dialogs: your own functions for expressions, and extra Python packages."""

import importlib
import os
import shutil
import sys
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QProcess, Qt
from PySide6.QtGui import QDesktopServices, QFont, QFontDatabase, QKeySequence, QShortcut, QTextCursor
from PySide6.QtCore import QUrl
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QLineEdit, QListWidget, QPlainTextEdit,
    QPushButton, QVBoxLayout,
)

from .theme import error_color
from .. import expressions, userscript


def _mono() -> QFont:
    font = QFontDatabase.systemFont(QFontDatabase.FixedFont)
    font.setPointSize(max(font.pointSize(), 10))
    return font


def apply_user_functions() -> str | None:
    """Load the saved user_functions.py into the expressions; returns an error or None."""
    names, version, error = userscript.load()
    if error is None:
        expressions.set_user_namespace(names, version, source=userscript.read_text())
    return error


class UserFunctionsDialog(QDialog):
    """Editor for user_functions.py. on_applied() is called after a successful save."""

    def __init__(self, parent=None, on_applied: Callable[[], None] | None = None):
        super().__init__(parent)
        self.setWindowTitle("User functions")
        self.resize(820, 680)
        self.on_applied = on_applied
        lay = QVBoxLayout(self)
        intro = QLabel(
            "Python code whose functions, imports and constants can be used in every expression "
            "(names starting with _ are private). <b>@elementwise</b> / <b>@rowwise</b> let a function "
            "run for all files at once. Saved in your user profile - program updates do not touch it.<br>"
            f"<a href='file'>{userscript.path()}</a>")
        intro.setWordWrap(True)
        intro.setTextInteractionFlags(Qt.TextBrowserInteraction)
        intro.linkActivated.connect(self._open_folder)
        lay.addWidget(intro)
        self.editor = QPlainTextEdit()
        self.editor.setFont(_mono())
        self.editor.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.editor.setTabStopDistance(4 * self.editor.fontMetrics().horizontalAdvance(" "))
        self.editor.setPlainText(userscript.read_text())
        lay.addWidget(self.editor, 1)
        self.status = QPlainTextEdit()
        self.status.setReadOnly(True)
        self.status.setFont(_mono())
        self.status.setMaximumHeight(150)
        lay.addWidget(self.status)
        self._show_names()

        buttons = QDialogButtonBox()
        self.save_btn = buttons.addButton("Save and use", QDialogButtonBox.AcceptRole)
        revert = buttons.addButton("Reload from file", QDialogButtonBox.ResetRole)
        example = buttons.addButton("Insert example", QDialogButtonBox.ResetRole)
        buttons.addButton(QDialogButtonBox.Close)
        buttons.accepted.connect(self.save)
        buttons.rejected.connect(self.reject)
        revert.clicked.connect(lambda: self.editor.setPlainText(userscript.read_text()))
        example.clicked.connect(self._insert_example)
        lay.addWidget(buttons)
        QShortcut(QKeySequence.Save, self, activated=self.save)

    def _open_folder(self, _link=None) -> None:
        folder = userscript.config_dir()
        folder.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def _insert_example(self) -> None:
        self.editor.setPlainText(self.editor.toPlainText().rstrip() + "\n\n\n" + userscript.TEMPLATE.split('"""', 2)[2])

    def _show_names(self, prefix: str = "") -> None:
        names = sorted(n for n, v in expressions.USER_NAMES.items()
                       if not (isinstance(v, type(sys)) and n == "np") and n not in ("elementwise", "rowwise"))
        self.status.setStyleSheet("")
        self.status.setPlainText(prefix + ("Usable in expressions: " + ", ".join(names) if names
                                           else "Nothing defined yet."))

    def save(self) -> None:
        text = self.editor.toPlainText()
        try:
            names = userscript.run(text)
        except Exception:  # noqa: BLE001 - shown to the user
            self.status.setStyleSheet(f"color: {error_color()};")
            self.status.setPlainText("Not used - fix this first (the file was not changed):\n\n"
                                     + userscript.format_error())
            return
        userscript.write_text(text)
        import hashlib
        expressions.set_user_namespace(names, hashlib.sha1(text.encode("utf-8")).hexdigest()[:12], source=text)
        self._show_names("Saved and in use.  ")
        if self.on_applied is not None:
            self.on_applied()


# --------------------------------------------------------------- packages ---
def packages_file() -> Path:
    return userscript.config_dir() / "packages.txt"


def _installed_marker() -> Path:
    return Path(sys.prefix) / "npyviewer-packages.txt"  # inside .venv: gone when it is rebuilt


def find_uv() -> str | None:
    env = os.environ.get("NPYVIEWER_UV")
    if env and Path(env).exists():
        return env
    found = shutil.which("uv")
    if found:
        return found
    project = Path(__file__).resolve().parents[3]
    for candidate in (project / ".uv" / "uv.exe", project / ".uv" / "bin" / "uv.exe",
                      Path.home() / ".local" / "bin" / "uv.exe", Path.home() / ".local" / "bin" / "uv"):
        if candidate.exists():
            return str(candidate)
    return None


def _venv_python() -> str:
    if sys.platform == "win32":
        p = Path(sys.prefix) / "Scripts" / "python.exe"
        if p.exists():
            return str(p)
    return sys.executable


def read_packages() -> list[str]:
    try:
        return [l.strip() for l in packages_file().read_text(encoding="utf-8").splitlines()
                if l.strip() and not l.strip().startswith("#")]
    except OSError:
        return []


def write_packages(packages: list[str]) -> None:
    p = packages_file()
    p.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(dict.fromkeys(packages)) + ("\n" if packages else "")
    p.write_text(text, encoding="utf-8")
    try:
        _installed_marker().write_text(text, encoding="utf-8")
    except OSError:
        pass


class PackagesDialog(QDialog):
    """Install extra packages (scipy, ...) into the viewer's own Python with uv."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Install Python packages")
        self.resize(640, 520)
        self.uv = find_uv()
        lay = QVBoxLayout(self)
        info = QLabel(
            "Packages installed here can be imported in <b>Tools &rarr; User functions</b>. They are "
            "remembered for this computer and installed again automatically if the program's Python "
            "environment is rebuilt. Several at once: <code>scipy lmfit</code>; versions as in pip: "
            "<code>scipy&gt;=1.13</code>.")
        info.setWordWrap(True)
        lay.addWidget(info)
        row = QHBoxLayout()
        self.entry = QLineEdit()
        self.entry.setPlaceholderText("e.g. scipy")
        self.install_btn = QPushButton("Install")
        row.addWidget(self.entry, 1)
        row.addWidget(self.install_btn)
        lay.addLayout(row)
        lay.addWidget(QLabel("Installed by you on this computer:"))
        self.list = QListWidget()
        self.list.addItems(read_packages())
        self.list.setMaximumHeight(120)
        lay.addWidget(self.list)
        remove = QPushButton("Forget selected (not installed again after a rebuild)")
        lay.addWidget(remove, 0, Qt.AlignLeft)
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        self.output.setFont(_mono())
        lay.addWidget(self.output, 1)
        close = QDialogButtonBox(QDialogButtonBox.Close)
        close.rejected.connect(self.reject)
        lay.addWidget(close)
        self.install_btn.clicked.connect(self.install)
        self.entry.returnPressed.connect(self.install)
        remove.clicked.connect(self._forget)
        self.proc: QProcess | None = None
        if self.uv is None:
            self.output.setPlainText("uv was not found, so packages cannot be installed from here.\n"
                                     "Start NPY Viewer with its launcher (npyviewer-launcher.exe), which knows "
                                     "where uv is.")
            self.install_btn.setEnabled(False)

    def _forget(self) -> None:
        for item in self.list.selectedItems():
            self.list.takeItem(self.list.row(item))
        write_packages([self.list.item(i).text() for i in range(self.list.count())])

    def install(self) -> None:
        packages = self.entry.text().split()
        if not packages or self.uv is None or self.proc is not None:
            return
        self.output.setPlainText(f"Installing {' '.join(packages)} …\n")
        self.install_btn.setEnabled(False)
        self.proc = QProcess(self)
        self.proc.setProcessChannelMode(QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self._read)
        self.proc.finished.connect(lambda code, _status: self._done(code, packages))
        self.proc.start(self.uv, ["pip", "install", "--python", _venv_python(), *packages])

    def _read(self) -> None:
        text = bytes(self.proc.readAllStandardOutput()).decode("utf-8", "replace")
        self.output.moveCursor(QTextCursor.MoveOperation.End)
        self.output.insertPlainText(text)
        self.output.ensureCursorVisible()

    def _done(self, code: int, packages: list[str]) -> None:
        self.proc = None
        self.install_btn.setEnabled(True)
        if code == 0:
            known = [self.list.item(i).text() for i in range(self.list.count())]
            for p in packages:
                if p not in known:
                    self.list.addItem(p)
            write_packages([self.list.item(i).text() for i in range(self.list.count())])
            importlib.invalidate_caches()
            self.output.appendPlainText("\nDone - the packages can be imported now (no restart needed).")
            self.entry.clear()
        else:
            self.output.appendPlainText(f"\nInstalling failed (exit code {code}).")
