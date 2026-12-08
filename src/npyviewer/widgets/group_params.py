"""Tools → Group parameters: the values of gparam("name", group_value, default=...)
for every group of files, edited in a table.

The values are stored in the variable whose expression uses gparam (Variable.params,
{name: {group label: text}}), so they are saved with the plot setup and figures.
A text is a Python expression (e.g. [145000, 120, 1000]); empty = the default.
"""

from typing import Callable

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QPushButton, QScrollArea,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

GREY = QBrush(QColor(140, 140, 140))
INTRO = (
    "Values that differ between groups of files: in an expression write e.g.<br>"
    "<code>p0 = gparam(\"p0\", freq1_Hz, default=[145000, 120, 1000])</code><br>"
    "and every file gets the value of its group (files with the same freq1_Hz) from the table below. "
    "An empty cell uses the default. Values are Python expressions; they are saved with the plot setup."
)


class GroupParamsDialog(QDialog):
    def __init__(self, variables_provider: Callable[[], list], changed: Callable[[], None], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Group parameters")
        self.resize(560, 480)
        self.variables_provider = variables_provider
        self.changed = changed
        self.info: dict[str, dict] = {}
        self._structure = None
        self._tables: dict[str, QTableWidget] = {}

        intro = QLabel(INTRO)
        intro.setWordWrap(True)
        intro.setTextFormat(Qt.RichText)
        self.body = QWidget()
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.body)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.close)
        layout = QVBoxLayout(self)
        layout.addWidget(intro)
        layout.addWidget(scroll, 1)
        layout.addWidget(buttons)
        self.refresh({})

    # ------------------------------------------------------------ data
    def _owner(self, name: str):
        """The variable whose expression uses gparam(name, ...)."""
        info = self.info.get(name, {})
        variables = self.variables_provider()
        for v in variables:
            if v.name == info.get("owner"):
                return v
        for v in variables:
            if v.is_expr and f'"{name}"' in v.expr.replace("'", '"') and "gparam" in v.expr:
                return v
        return None

    def _params_in_setup(self) -> list[str]:
        """gparam names used in the plot setup (found even before a computation)."""
        import ast
        names = []
        for v in self.variables_provider():
            if v.is_expr and "gparam" in (v.expr or ""):
                try:
                    tree = ast.parse(v.expr, mode="eval")
                except SyntaxError:
                    continue
                for node in ast.walk(tree):
                    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "gparam"
                            and node.args and isinstance(node.args[0], ast.Constant)
                            and isinstance(node.args[0].value, str) and node.args[0].value not in names):
                        names.append(node.args[0].value)
        return names

    def _rows(self, name: str) -> list[tuple[str, int | None]]:
        """(group label, files or None if no ticked file has it) for parameter `name`."""
        groups = list(self.info.get(name, {}).get("groups", []))
        seen = {label for label, _ in groups}
        owner = self._owner(name)
        stored = (owner.params.get(name, {}) if owner is not None else {}) or {}
        extra = [(label, None) for label in stored if label not in seen]
        return groups + sorted(extra)

    # ------------------------------------------------------------ view
    def refresh(self, info: dict) -> None:
        """New groups from a finished computation (main window)."""
        self.info = dict(info)
        names = self._params_in_setup()
        structure = tuple((n, tuple(self._rows(n)), self.info.get(n, {}).get("default")) for n in names)
        if structure == self._structure:
            return
        self._structure = structure
        while self.body_layout.count():
            item = self.body_layout.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        self._tables.clear()
        if not names:
            empty = QLabel("No expression uses gparam(...) yet.")
            empty.setStyleSheet("color: gray")
            self.body_layout.addWidget(empty)
        for name in names:
            self.body_layout.addWidget(self._section(name))
        self.body_layout.addStretch()

    def _section(self, name: str) -> QGroupBox:
        info = self.info.get(name, {})
        owner = self._owner(name)
        default = info.get("default")
        title = f'gparam "{name}"'
        if info.get("by"):
            title += f", groups by {info['by']}"
        if owner is not None:
            title += f" (in {owner.name})"
        box = QGroupBox(title)
        table = QTableWidget(0, 3)
        table.setHorizontalHeaderLabels(["Group", "Files", "Value"])
        table.verticalHeader().hide()
        hh = table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(2, QHeaderView.Stretch)
        stored = (owner.params.get(name, {}) if owner is not None else {}) or {}
        rows = self._rows(name)
        table.setRowCount(len(rows))
        for r, (label, n) in enumerate(rows):
            g = QTableWidgetItem(label)
            g.setFlags(g.flags() & ~Qt.ItemIsEditable)
            c = QTableWidgetItem("no ticked file" if n is None else str(n))
            c.setFlags(c.flags() & ~Qt.ItemIsEditable)
            if n is None:
                g.setForeground(GREY)
                c.setForeground(GREY)
            v = QTableWidgetItem(stored.get(label, ""))
            v.setToolTip(f"Empty: the default ({default})" if default is not None else
                         "Empty: no value (give gparam a default=)")
            table.setItem(r, 0, g)
            table.setItem(r, 1, c)
            table.setItem(r, 2, v)
        table.itemChanged.connect(lambda item, nm=name, t=table: self._on_edit(nm, t, item))
        self._tables[name] = table
        table.setMinimumHeight(min(320, 40 + 26 * max(1, len(rows))))

        fill = QPushButton("Fill empty with default")
        fill.setEnabled(default is not None and owner is not None and not default.startswith("array "))
        fill.clicked.connect(lambda _=False, nm=name, t=table, d=default: self._fill(nm, t, d))
        clear = QPushButton("Clear all")
        clear.clicked.connect(lambda _=False, nm=name, t=table: self._clear(nm, t))
        note = QLabel(f"default: {default}" if default is not None else "no default")
        note.setStyleSheet("color: gray")
        row = QHBoxLayout()
        row.addWidget(note, 1)
        row.addWidget(fill)
        row.addWidget(clear)
        layout = QVBoxLayout(box)
        layout.addWidget(table)
        layout.addLayout(row)
        return box

    def _store(self, name: str, table: QTableWidget) -> None:
        owner = self._owner(name)
        if owner is None:
            return
        values = {}
        for r in range(table.rowCount()):
            text = table.item(r, 2).text().strip()
            if text:
                values[table.item(r, 0).text()] = text
        if values:
            owner.params[name] = values
        else:
            owner.params.pop(name, None)
        self.changed()

    def _on_edit(self, name, table, item) -> None:
        if item.column() == 2:
            self._store(name, table)

    def _fill(self, name, table, default) -> None:
        table.blockSignals(True)
        for r in range(table.rowCount()):
            if not table.item(r, 2).text().strip():
                table.item(r, 2).setText(default)
        table.blockSignals(False)
        self._store(name, table)

    def _clear(self, name, table) -> None:
        table.blockSignals(True)
        for r in range(table.rowCount()):
            table.item(r, 2).setText("")
        table.blockSignals(False)
        self._store(name, table)

