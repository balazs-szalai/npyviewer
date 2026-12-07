"""Dialog for creating / editing a computed variable."""

from typing import Callable

from PySide6.QtCore import QTimer
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QFormLayout, QLabel, QLineEdit, QVBoxLayout,
)

HELP = (
    "Write a NumPy expression. You can use the variables in the Plot setup, "
    "top-level keys of the file, <b>d</b> (the whole file, e.g. "
    "<code>d['meta']['T_mK']</code>) and every NumPy function directly: "
    "<code>sqrt, abs, arctan2, unwrap, angle, mean, gradient, cumsum, fft.fft, …</code><br>"
    "Helpers: <code>movavg(a, n), db(a), normalize(a), deg(a), rad(a)</code><br><br>"
    "Examples: <code>sqrt(x**2 + y**2)</code> &nbsp; <code>arctan2(y, x)</code> &nbsp; "
    "<code>time * 1e3</code> &nbsp; <code>signal - mean(signal)</code>"
)


class ExpressionDialog(QDialog):
    def __init__(
        self,
        name: str,
        expr: str,
        names: list[str],
        tester: Callable[[str], str],
        is_valid_name: Callable[[str], bool],
        parent=None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Computed variable")
        self.setMinimumWidth(560)
        self._tester = tester
        self._is_valid_name = is_valid_name

        mono = QFontDatabase.systemFont(QFontDatabase.FixedFont)
        self.name_edit = QLineEdit(name)
        self.expr_edit = QLineEdit(expr)
        self.expr_edit.setFont(mono)
        self.expr_edit.setPlaceholderText("e.g. sqrt(x**2 + y**2)")

        help_label = QLabel(HELP)
        help_label.setWordWrap(True)
        names_label = QLabel("<b>Available names:</b> " + (", ".join(names) or "(none yet)"))
        names_label.setWordWrap(True)
        self.preview = QLabel()
        self.preview.setFont(mono)
        self.preview.setWordWrap(True)

        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)

        form = QFormLayout()
        form.addRow("Name:", self.name_edit)
        form.addRow("Expression:", self.expr_edit)
        form.addRow("Result:", self.preview)

        layout = QVBoxLayout(self)
        layout.addWidget(help_label)
        layout.addWidget(names_label)
        layout.addLayout(form)
        layout.addWidget(self.buttons)

        # the preview computes the expression on the data: wait until typing pauses
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(250)
        self._preview_timer.timeout.connect(self._update_preview)
        self.name_edit.textChanged.connect(self._validate)
        self.expr_edit.textChanged.connect(self._validate)
        self.expr_edit.textChanged.connect(lambda _: self._preview_timer.start())
        self._validate()
        self._update_preview()
        self.expr_edit.setFocus()

    def _update_preview(self) -> None:
        expr = self.expr_edit.text()
        self.preview.setText(self._tester(expr) if expr.strip() else "")

    def _validate(self) -> None:
        expr = self.expr_edit.text()
        ok = self._is_valid_name(self.name_edit.text().strip()) and bool(expr.strip())
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(ok)

    def values(self) -> tuple[str, str]:
        return self.name_edit.text().strip(), self.expr_edit.text().strip()
