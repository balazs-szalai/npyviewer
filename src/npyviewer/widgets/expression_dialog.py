"""Dialog for creating / editing a computed variable."""

import threading
import time
from typing import Callable

from PySide6.QtCore import QTimer
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QLabel, QLineEdit, QVBoxLayout,
)

COMPUTE_MODES = [  # (variable.compute, label, tooltip)
    ("auto", "Automatic",
     "Element-wise expressions and functions along rows are computed for all files at once, "
     "everything else per file (always correct)."),
    ("per_file", "Per file",
     "Always compute this expression separately for every file (spread over the threads)."),
    ("all_files", "All files at once (as written)",
     "Evaluate the expression once on the stacked data: every file is a row, per-file numbers are "
     "columns (files, 1). It must keep one row per file - use axis=-1 and keepdims=True."),
]

HELP = (
    "Write a NumPy expression. You can use the variables in the Plot setup, "
    "top-level keys of the file, <b>d</b> (the whole file, e.g. "
    "<code>d['meta']['T_mK']</code>) and every NumPy function directly: "
    "<code>sqrt, abs, arctan2, unwrap, angle, mean, gradient, cumsum, fft.fft, …</code><br>"
    "Helpers: <code>movavg(a, n), db(a), normalize(a), deg(a), rad(a)</code><br><br>"
    "Examples: <code>sqrt(x**2 + y**2)</code> &nbsp; <code>arctan2(y, x)</code> &nbsp; "
    "<code>time * 1e3</code> &nbsp; <code>signal - mean(signal)</code> &nbsp; "
    "<code>y - fmean(y)</code> (fmean &amp; co.: over all files)"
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
        compute: str = "auto",
        remember: bool = False,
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

        self.compute_box = QComboBox()
        for key, label, tip in COMPUTE_MODES:
            self.compute_box.addItem(label, key)
            self.compute_box.setItemData(self.compute_box.count() - 1, tip, 3)  # Qt.ToolTipRole
        self.compute_box.setCurrentIndex(max(0, [m[0] for m in COMPUTE_MODES].index(compute)
                                             if compute in [m[0] for m in COMPUTE_MODES] else 0))
        self.compute_box.setToolTip("How the expression is computed for many files (Automatic is right "
                                    "almost always).")
        self.remember_box = QCheckBox("Remember earlier results")
        self.remember_box.setChecked(remember)
        self.remember_box.setToolTip(
            "For expensive expressions: keep the results of earlier versions (e.g. before a parameter "
            "was changed), so going back is instant. Costs memory; normally only the current results are kept.")

        form = QFormLayout()
        form.addRow("Name:", self.name_edit)
        form.addRow("Expression:", self.expr_edit)
        form.addRow("Result:", self.preview)
        form.addRow("Computation:", self.compute_box)
        form.addRow("", self.remember_box)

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
        """Compute the preview in a background thread (fmean & co. over many files can
        take a while); a newer expression makes an older, unfinished preview obsolete."""
        expr = self.expr_edit.text()
        self._generation = getattr(self, "_generation", 0) + 1
        if not expr.strip():
            self.preview.setText("")
            return
        generation, box = self._generation, {}

        def run():
            try:
                box["text"] = self._tester(expr)
            except Exception as e:  # noqa: BLE001 - shown in the preview
                box["text"] = f"⚠ {type(e).__name__}: {e}"

        thread = threading.Thread(target=run, daemon=True, name="npyviewer-preview")
        thread.start()
        thread.join(0.05)  # quick ones appear at once
        started = time.perf_counter()

        def poll():
            if generation != self._generation:
                return  # a newer expression is being previewed
            if "text" in box:
                self.preview.setText(box["text"])
                return
            if time.perf_counter() - started > 0.2:
                self.preview.setText("computing…")
            QTimer.singleShot(50, poll)
        poll()

    def _validate(self) -> None:
        expr = self.expr_edit.text()
        ok = self._is_valid_name(self.name_edit.text().strip()) and bool(expr.strip())
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(ok)

    def values(self) -> tuple[str, str]:
        return self.name_edit.text().strip(), self.expr_edit.text().strip()

    def options(self) -> tuple[str, bool]:
        """(compute mode, remember)"""
        return self.compute_box.currentData(), self.remember_box.isChecked()
