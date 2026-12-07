"""Manage saved figures: load, rename, delete, export, import."""

from datetime import datetime
from typing import Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog, QFileDialog, QHBoxLayout, QInputDialog, QLabel, QListWidget, QListWidgetItem,
    QMessageBox, QPushButton, QVBoxLayout,
)

from ..figures import FILE_SUFFIX, FigureStore, describe, export_file, import_file


def _when(iso: str) -> str:
    try:
        return datetime.fromisoformat(iso).strftime("%Y-%m-%d %H:%M")
    except (TypeError, ValueError):
        return ""


class FiguresDialog(QDialog):
    def __init__(self, store: FigureStore, load: Callable[[str], bool], start_dir: str = "", parent=None):
        super().__init__(parent)
        self.setWindowTitle("Saved figures")
        self.resize(560, 420)
        self.store = store
        self._load = load
        self._start_dir = start_dir

        self.list = QListWidget()
        self.list.itemDoubleClicked.connect(lambda _: self.load_selected())
        self.list.currentItemChanged.connect(self._update_buttons)
        self.empty = QLabel("No saved figures yet. Use Figures → Save figure as… to save the current one.")
        self.empty.setWordWrap(True)
        self.empty.setStyleSheet("color: #777")

        def btn(text, slot, tip):
            b = QPushButton(text)
            b.clicked.connect(slot)
            b.setToolTip(tip)
            return b

        self.b_load = btn("Load", self.load_selected, "Replace the current figure with this one (double-click works too)")
        self.b_rename = btn("Rename…", self.rename_selected, "Give the figure another name")
        self.b_delete = btn("Delete", self.delete_selected, "Remove the saved figure")
        self.b_export = btn("Export…", self.export_selected, "Save the figure to a file, e.g. next to the data or for a colleague")
        b_import = btn("Import…", self.import_files, "Add figures from exported files")
        b_close = btn("Close", self.reject, "")

        buttons = QVBoxLayout()
        for b in (self.b_load, self.b_rename, self.b_delete, self.b_export, b_import):
            buttons.addWidget(b)
        buttons.addStretch()
        buttons.addWidget(b_close)

        row = QHBoxLayout()
        left = QVBoxLayout()
        left.addWidget(self.list)
        left.addWidget(self.empty)
        row.addLayout(left, 1)
        row.addLayout(buttons)
        layout = QVBoxLayout(self)
        layout.addLayout(row)
        self.refresh()

    # ----------------------------------------------------------------- list
    def refresh(self, select: str | None = None) -> None:
        self.list.clear()
        for name in self.store.names():
            entry = self.store.get(name) or {}
            item = QListWidgetItem(f"{name}\n    {describe(entry)}   ·   {_when(entry.get('saved', ''))}")
            item.setData(Qt.UserRole, name)
            item.setToolTip("\n".join(f"{v['name']}: {v.get('expr') or ' / '.join(map(str, v.get('path') or []))}"
                                      f"  [{v.get('role', '')}]" for v in entry.get("variables", [])))
            self.list.addItem(item)
            if name == select:
                self.list.setCurrentItem(item)
        if self.list.currentItem() is None and self.list.count():
            self.list.setCurrentRow(0)
        self.empty.setVisible(self.list.count() == 0)
        self._update_buttons()

    def _selected(self) -> str | None:
        item = self.list.currentItem()
        return item.data(Qt.UserRole) if item else None

    def _update_buttons(self, *_):
        on = self._selected() is not None
        for b in (self.b_load, self.b_rename, self.b_delete, self.b_export):
            b.setEnabled(on)

    # -------------------------------------------------------------- actions
    def load_selected(self) -> None:
        name = self._selected()
        if name and self._load(name):
            self.accept()

    def rename_selected(self) -> None:
        old = self._selected()
        if not old:
            return
        new, ok = QInputDialog.getText(self, "Rename figure", "New name:", text=old)
        new = new.strip()
        if not ok or not new or new == old:
            return
        if self.store.get(new) is not None:
            QMessageBox.warning(self, "Name in use", f"There is already a figure called “{new}”.")
            return
        self.store.rename(old, new)
        self.refresh(select=new)

    def delete_selected(self) -> None:
        name = self._selected()
        if name and QMessageBox.question(self, "Delete figure", f"Delete the saved figure “{name}”?") == QMessageBox.Yes:
            self.store.delete(name)
            self.refresh()

    def export_selected(self) -> None:
        name = self._selected()
        if not name:
            return
        safe = "".join(c if c.isalnum() or c in " -_." else "_" for c in name).strip() or "figure"
        default = f"{self._start_dir}/{safe}{FILE_SUFFIX}" if self._start_dir else f"{safe}{FILE_SUFFIX}"
        path, _ = QFileDialog.getSaveFileName(self, "Export figure", default,
                                              f"NPY Viewer figure (*{FILE_SUFFIX});;All files (*)")
        if path:
            try:
                export_file(path, name, self.store.get(name) or {})
            except OSError as e:
                QMessageBox.critical(self, "Could not save", str(e))

    def import_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Import figures", self._start_dir,
                                                f"NPY Viewer figure (*{FILE_SUFFIX} *.json);;All files (*)")
        last, errors = None, []
        for path in paths:
            try:
                name, entry = import_file(path)
            except ValueError as e:
                errors.append(str(e))
                continue
            existing = self.store.find_same(entry)
            if existing:  # already there - nothing to add
                last = existing
                continue
            last = self.store.unique_name(name)
            self.store.put(last, entry)
        if errors:
            QMessageBox.warning(self, "Some files were not imported", "\n".join(errors))
        self.refresh(select=last)
