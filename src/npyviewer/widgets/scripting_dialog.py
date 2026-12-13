"""Tools -> Use in Python scripts & notebooks: where the viewer's Python is, how to pick it in
VS Code / Jupyter, a one-click Jupyter kernel, and how to add npyviewer to another project."""

from pathlib import Path

from PySide6.QtCore import QProcess
from PySide6.QtGui import QGuiApplication, QTextCursor
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit, QPushButton, QVBoxLayout,
)

from .user_dialogs import _mono, _venv_python, find_uv, read_packages, write_packages

PROJECT = Path(__file__).resolve().parents[3]  # the folder with pyproject.toml
KERNEL_NAME = "npyviewer"
KERNEL_TITLE = "NPY Viewer"


def _copy_row(text: str) -> QHBoxLayout:
    row = QHBoxLayout()
    edit = QLineEdit(text)
    edit.setReadOnly(True)
    edit.setFont(_mono())
    button = QPushButton("Copy")
    button.clicked.connect(lambda: QGuiApplication.clipboard().setText(text))
    row.addWidget(edit, 1)
    row.addWidget(button)
    return row


class ScriptingDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Use NPY Viewer in Python scripts and notebooks")
        self.resize(760, 640)
        self.python = _venv_python()
        self.uv = find_uv()
        lay = QVBoxLayout(self)

        def text(html):
            label = QLabel(html)
            label.setWordWrap(True)
            label.setOpenExternalLinks(True)
            lay.addWidget(label)

        text("<b>import npyviewer as nv</b> works in the viewer's own Python, which has numpy, matplotlib and "
             "the packages you installed (Tools &rarr; Install Python packages). Pick it as the interpreter "
             "&ndash; no <code>sys.path</code> changes needed:")
        lay.addLayout(_copy_row(self.python))
        text("<b>VS Code, scripts:</b> Ctrl+Shift+P &rarr; <i>Python: Select Interpreter</i> &rarr; <i>Enter "
             "interpreter path&hellip;</i> &rarr; paste the path above (once per workspace).<br>"
             "<b>VS Code / Jupyter, notebooks:</b> click <i>Set up notebooks</i> below once; then choose the kernel "
             f"<i>{KERNEL_TITLE}</i> (VS Code: kernel picker at the top right &rarr; <i>Select Another Kernel</i> "
             "&rarr; <i>Jupyter Kernel&hellip;</i>). It works in any folder.")
        row = QHBoxLayout()
        self.kernel_button = QPushButton("Set up notebooks (install ipykernel, add the kernel)")
        self.kernel_button.clicked.connect(self.setup_kernel)
        row.addWidget(self.kernel_button)
        row.addStretch(1)
        lay.addLayout(row)
        text("<b>From a terminal:</b>")
        lay.addLayout(_copy_row(f'uv run --project "{PROJECT}" python your_script.py'))
        text("<b>In a project of your own</b> (its own environment): add npyviewer from this folder &ndash; it "
             "follows updates of the viewer automatically (editable):")
        lay.addLayout(_copy_row(f'uv add --editable "{PROJECT}"'))
        lay.addLayout(_copy_row(f'pip install -e "{PROJECT}"'))
        text("<b>A start:</b> File &rarr; <i>Export as NPY Viewer script</i> writes the current files, plot setup "
             "and figure as a script to extend. Details: Help &rarr; <i>Using NPY Viewer from Python scripts</i>. "
             "On Windows put a script's work under <code>if __name__ == \"__main__\":</code> (not needed in "
             "notebooks).")
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        self.output.setFont(_mono())
        self.output.setPlaceholderText("(output of the setup)")
        lay.addWidget(self.output, 1)
        close = QDialogButtonBox(QDialogButtonBox.Close)
        close.rejected.connect(self.reject)
        lay.addWidget(close)
        self.proc = None
        self._steps = []

    # ---- notebook kernel: ipykernel into the viewer's Python, then register it for Jupyter / VS Code
    def setup_kernel(self) -> None:
        if self.proc is not None:
            return
        steps = []
        try:
            import ipykernel  # noqa: F401
            have = True
        except ImportError:
            have = False
        if not have:
            if self.uv is None:
                self.output.setPlainText("uv was not found, so ipykernel cannot be installed from here. Start the "
                                         "viewer with its launcher, or install it with: pip install ipykernel")
                return
            steps.append((self.uv, ["pip", "install", "--python", self.python, "ipykernel"]))
        steps.append((self.python, ["-m", "ipykernel", "install", "--user", "--name", KERNEL_NAME,
                                    "--display-name", KERNEL_TITLE]))
        self._steps = steps
        self.output.setPlainText("")
        self.kernel_button.setEnabled(False)
        self._next(0)

    def _next(self, code: int) -> None:
        if code != 0:
            self.output.appendPlainText(f"\nFailed (exit code {code}).")
            self._finish()
            return
        if not self._steps:
            known = read_packages()
            if "ipykernel" not in known:
                write_packages(known + ["ipykernel"])  # installed again if the environment is rebuilt
            self.output.appendPlainText(f"\nDone: choose the kernel '{KERNEL_TITLE}' in VS Code or Jupyter "
                                        "(VS Code may need a reload: Ctrl+Shift+P -> Developer: Reload Window).")
            self._finish()
            return
        program, args = self._steps.pop(0)
        self.output.appendPlainText("> " + " ".join([Path(program).name, *args]))
        self.proc = QProcess(self)
        self.proc.setProcessChannelMode(QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self._read)
        self.proc.finished.connect(lambda c, _s: self._next(c))
        self.proc.errorOccurred.connect(lambda _e: (self.output.appendPlainText(
            f"Could not start {program}"), self._finish()))
        self.proc.start(program, args)

    def _read(self) -> None:
        data = bytes(self.proc.readAllStandardOutput()).decode("utf-8", "replace")
        self.output.moveCursor(QTextCursor.MoveOperation.End)
        self.output.insertPlainText(data)
        self.output.ensureCursorVisible()

    def _finish(self) -> None:
        self.proc = None
        self._steps = []
        self.kernel_button.setEnabled(True)

