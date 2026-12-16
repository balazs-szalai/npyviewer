"""Panel listing plot variables: file data or expressions, with roles and layout."""

import keyword
from typing import Any, Callable

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QMenu, QPushButton,
    QSpinBox, QTableWidget, QTableWidgetItem, QToolButton, QVBoxLayout, QWidget,
)

from ..datapath import name_for_path, unique_name
from ..introspect import shape_str, type_name
from ..expressions import rename_in_expression
from ..evaluation import NotComputed, NotKept
from ..plotspec import Variable, available_names, evaluate_all
from .expression_dialog import ExpressionDialog
from .theme import error_color

QUIET = (NotComputed, NotKept)  # not errors: values left out to save time / memory
MULTI = "\x00several"  # the subplot choice "Several subplots…" of an X


def _cells(var) -> list:
    """The subplots of a variable's cell ("a,b" -> ["a", "b"]; "" -> [] = all)."""
    return [c.strip() for c in str(getattr(var, "cell", "") or "").split(",") if c.strip()]

ROLE_LABELS = {"none": "—", "x": "X", "y": "Y", "f": "File value"}
ROLE_KEYS = list(ROLE_LABELS)
STYLE_TIP = (
    "Lines / heatmap (automatic): one line per file - and a heatmap for ONE 2-D array, e.g.\n"
    "  fstack(y) (all files stacked, one row per file) or any 2-D result. x comes from the X.\n"
    "Lines: always lines - a 2-D array as one line per row (rows along the X).\n"
    "Heatmap: always a heatmap - a 2-D array, or the 1-D arrays of the files stacked as its\n"
    "  rows (one row per file; for fmean(y, by=T) one per group).\n"
    "Heatmap, y = <variable>: the rows (or every point) placed at that variable's values:\n"
    "  a number per file (one per row), the same 1-D array for all, or an array per file / a\n"
    "  2-D array giving every point its own position (e.g. a temperature measured with each point).\n"
    "  Arrays per file for the X likewise place every point at its own x.\n"
    "Heatmap + projections: with the mean along x above and the mean of every row at the right.\n"
    "Averages over files are expressions: fmean(y, x), fmedian(y), fmean(y, by=T), ...\n"
    "Vertical / Horizontal lines: a line across the subplot at each value (a number or numbers\n"
    "  per file, e.g. a fitted resonance frequency; the same for all files: one line).\n"
    "Fixed lines (x = 5, y = 0, line(...)): Figure → Layout… → Lines."
)
COL_NAME, COL_DEF, COL_ROLE, COL_ROW, COL_COL, COL_STYLE, COL_LAYER, COL_LEG, COL_RES = range(9)
HEADERS = ["Name", "Definition", "Role", "Row", "Col", "Style", "Layer", "Legend", "Result"]
LAYER_TIP = (
    "Drawing order in the subplot: higher layers on top (e.g. lines over a heatmap - or a\n"
    "heatmap over lines). auto (all 0): heatmaps below lines below vertical / horizontal lines.\n"
    "Only within one y axis (a second y axis on the right is always drawn over the left one)."
)
LEGEND_TIP = (
    "What the variable's lines are called in the legend (double-click to edit). Empty: automatic.\n"
    "Text with {values}: any variable with one value for the line's files - for a line per file\n"
    "that file's values, for fmean(..., by=f1) the group's, e.g.\n"
    "   mean of psd, f1 = {f1:g} Hz     T = {T:.2f} K     {file}     {name} ({n} files)\n"
    "{name} = the variable, {file} = the file, {n} = number of files, {auto} = the automatic text;\n"
    "formats after a colon as in Python (:g, :.3f, :.2e). Lines with the same text share one entry.\n"
    "-  = not in the legend. Per subplot on / off: Figure -> Layout... -> Legend."
)
ERROR_BRUSH = QBrush(QColor(200, 40, 40))
ROLE_TIP = (
    "X: x axis of a column (a column without its own X uses the first X)\n"
    "Y: plotted in subplot (Row, Col)\n"
    "File value: one number per file (e.g. a field or temperature from the\n"
    "file's metadata). Used as the heatmap y axis and to colour lines by file.\n"
    "—: not plotted, but usable in expressions"
)

class _LayerSpin(QSpinBox):
    """Plot setup -> Layer: 0 shows as "auto"."""

    def textFromValue(self, value: int) -> str:
        return "auto" if value == 0 else str(value)

    def valueFromText(self, text: str) -> int:
        return 0 if text.strip().lower() in ("auto", "") else int(text)

    def validate(self, text, pos):
        from PySide6.QtGui import QValidator
        t = text.strip().lower()
        if t in ("auto", "") or "auto".startswith(t) or t.lstrip("-").isdigit() or t == "-":
            return QValidator.Acceptable if t not in ("", "-") and (t == "auto" or t.lstrip("-").isdigit()) \
                else QValidator.Intermediate, text, pos
        return QValidator.Invalid, text, pos


# "where" for placing a new Y: "new_row" (below, in the active column),
# "new_col" (row 1 of a new column) or a (row, col) tuple. For X: a column number.
Where = Any


def describe_short(value: Any) -> str:
    if isinstance(value, np.ndarray):
        return f"{shape_str(value)}  {value.dtype}"
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
        return f"{type_name(value)} = {value:.6g}"
    s = shape_str(value)
    return f"{type_name(value)} {s}".strip()


class PlotSetup(QWidget):
    changed = Signal()
    helpRequested = Signal(str)  # help topic id

    def __init__(self, parent=None):
        super().__init__(parent)
        self.vars: list[Variable] = []
        self.selection: tuple | None = None
        self.active_col = 1
        self.root_provider: Callable[[], Any] = lambda: None
        self.layout_provider: Callable[[], Any] | None = None  # the figure's free layout (or None)
        # value (or Exception) of a new expression after the given variables; the
        # main window replaces this with the cached, parallel evaluator
        self.expression_tester: Callable[[list, str], Any] = lambda upto, expr: evaluate_all(
            upto + [Variable("__test__", expr=expr)], self.root_provider())["__test__"]

        self.table = QTableWidget(0, len(HEADERS))
        self.table.setHorizontalHeaderLabels(HEADERS)
        self.table.horizontalHeaderItem(COL_ROLE).setToolTip(ROLE_TIP)
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(COL_DEF, QHeaderView.Stretch)
        self.table.horizontalHeaderItem(COL_LAYER).setToolTip(LAYER_TIP)
        self.table.horizontalHeaderItem(COL_LEG).setToolTip(LEGEND_TIP)
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._row_menu)
        for c in (COL_NAME, COL_ROLE, COL_ROW, COL_COL, COL_STYLE, COL_LAYER, COL_RES):
            hh.setSectionResizeMode(c, QHeaderView.ResizeToContents)
        self.table.itemChanged.connect(self._on_item_changed)
        self.table.cellDoubleClicked.connect(self._on_double_click)

        self.hint = QLabel(
            "Right-click items in the tree → <i>Use as X axis</i> / <i>Plot in new subplot</i> "
            "(or press <b>X</b> / <b>P</b>, <b>C</b> = new column). "
            "Add computed values with <i>+ Expression</i>."
        )
        self.hint.setWordWrap(True)
        self.message = QLabel()
        self.message.setStyleSheet(f"color: {error_color()}")

        def btn(text, slot, tip=""):
            b = QPushButton(text)
            b.clicked.connect(slot)
            b.setToolTip(tip)
            return b

        grid = QGridLayout()
        grid.addWidget(btn("+ Selected", self.add_selected, "Plot the item selected in the tree below the last subplot"), 0, 0)
        grid.addWidget(btn("+ Expression…", self.add_expression, "Computed variable, e.g. sqrt(x**2 + y**2)"), 0, 1)
        grid.addWidget(btn("Remove", self.remove_current), 0, 2)
        grid.addWidget(btn("▲", lambda: self.move_current(-1), "Move up (expressions can only use variables above them)"), 0, 3)
        grid.addWidget(btn("▼", lambda: self.move_current(+1), "Move down"), 0, 4)
        grid.addWidget(btn("All in one", self.all_in_one, "Every Y in a single subplot"), 1, 0)
        grid.addWidget(btn("Stack", self.stack, "One subplot each, below each other"), 1, 1)
        grid.addWidget(btn("Side by side", self.side_by_side, "One subplot each, next to each other"), 1, 2)
        grid.addWidget(btn("Clear", self.clear), 1, 3, 1, 2)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 0)
        header = QHBoxLayout()
        header.addWidget(QLabel("<b>Plot setup</b>"))
        header.addStretch()
        self.figures_button = QToolButton()
        self.figures_button.setText("Saved figures")
        self.figures_button.setToolTip("Save this figure under a name, or load a saved one")
        self.figures_button.setPopupMode(QToolButton.InstantPopup)
        self.figures_button.setAutoRaise(True)
        self.figures_button.hide()  # shown once the main window gives it its menu
        header.addWidget(self.figures_button)
        for text, topic, tip in (("Layout", "layout", "How rows, columns and shared axes work"),
                                 ("?", "setup", "Help: the Plot setup")):
            b = QToolButton()
            b.setText(text)
            b.setToolTip(tip)
            b.setAutoRaise(True)
            b.clicked.connect(lambda _=False, t=topic: self.helpRequested.emit(t))
            header.addWidget(b)
        layout.addLayout(header)
        layout.addWidget(self.table)
        layout.addWidget(self.hint)
        layout.addWidget(self.message)
        layout.addLayout(grid)
        self._rebuild()

    def set_figures_menu(self, menu) -> None:
        self.figures_button.setMenu(menu)
        self.figures_button.show()

    # ------------------------------------------------------------- queries
    def cells(self) -> list[tuple[int, int]]:
        return sorted({(v.row, v.col) for v in self.vars if v.role == "y"}, key=lambda rc: (rc[1], rc[0]))

    def columns(self) -> list[int]:
        return sorted({c for _, c in self.cells()})

    def _next_row(self, col: int) -> int:
        rows = [r for r, c in self.cells() if c == col]
        return max(rows) + 1 if rows else 1

    def _is_free_name(self, name: str, ignore: Variable | None = None) -> bool:
        return (
            name.isidentifier()
            and not keyword.iskeyword(name)
            and all(v.name != name for v in self.vars if v is not ignore)
        )

    # ------------------------------------------------------------ mutation
    def set_variables(self, variables: list[Variable]) -> None:
        self.vars = list(variables)
        cols = self.columns()
        self.active_col = cols[-1] if cols else 1
        self._rebuild()
        self.changed.emit()

    def set_selection(self, path: tuple) -> None:
        self.selection = path

    def add_variable(self, path=None, expr=None, role="y", where: Where = None, name=None) -> Variable:
        var = next((v for v in self.vars if path is not None and v.path == path), None)
        if var is None:
            base = name or (name_for_path(path) if path is not None else "expr")
            var = Variable(unique_name(base, {v.name for v in self.vars}), path, expr)
            self.vars.append(var)
        self._assign_role(var, role, where)
        self._rebuild()
        self.changed.emit()
        return var

    def _assign_role(self, var: Variable, role: str, where: Where = None) -> None:
        var.role = "none"  # so it doesn't count while computing the placement
        if role == "x":
            layout_names = self._layout_names()
            if layout_names:  # free layout: an X per subplot (or set of subplots)
                others = [v for v in self.vars if v is not var and v.role == "x"]
                covered = {c for v in others for c in _cells(v)}
                free = [n for n in layout_names if n not in covered]
                # a new X: the first subplot no X has yet (the first X: all subplots; none
                # left: it replaces the X of "all subplots")
                var.cell = "" if not others else (free[0] if free else "")
                for v in others:
                    if not _cells(var) and not _cells(v):
                        v.role = "none"
            else:
                var.col = where if isinstance(where, int) and where >= 1 else self.active_col
                for v in self.vars:
                    if v is not var and v.role == "x" and v.col == var.col:
                        v.role = "none"
        elif role == "f":
            for v in self.vars:
                if v is not var and v.role == "f":
                    v.role = "none"
        elif role == "y":
            if isinstance(where, tuple):
                var.row, var.col = where
            elif where == "new_col":
                cols = self.columns()
                var.row, var.col = 1, (max(cols) + 1 if cols else 1)
            else:  # new row below, in the active column
                col = self.active_col if self.active_col in self.columns() or not self.columns() else self.columns()[-1]
                var.row, var.col = self._next_row(col), col
            self.active_col = var.col
        var.role = role

    def add_selected(self) -> None:
        if self.selection is not None:
            self.add_variable(path=self.selection, role="y")

    def add_expression(self) -> None:
        self._edit_expression(None)

    def _edit_expression(self, var: Variable | None) -> None:
        root = self.root_provider()
        others = [v for v in self.vars if v is not var]
        upto = self.vars[: self.vars.index(var)] if var else self.vars

        def tester(expr: str) -> str:
            val = self.expression_tester(upto, expr)
            if isinstance(val, Exception):
                return f"⚠ {type(val).__name__}: {val}"
            return describe_short(val)

        dlg = ExpressionDialog(
            name=var.name if var else unique_name("r", {v.name for v in self.vars}),
            expr=var.expr if var else "",
            names=available_names(others, root),
            tester=tester,
            is_valid_name=lambda n: self._is_free_name(n, ignore=var),
            parent=self,
            compute=var.compute if var else "auto",
            remember=var.remember if var else False,
        )
        if not dlg.exec():
            return
        name, expr = dlg.values()
        compute, remember = dlg.options()
        if var is None:
            new = self.add_variable(expr=expr, role="y", name=name)
            if (compute, remember) != ("auto", False):
                new.compute, new.remember = compute, remember
                self.changed.emit()
        else:
            self._rename(var, name)
            var.expr = expr
            var.compute, var.remember = compute, remember
            self._rebuild()
            self.changed.emit()

    def _rename(self, var: Variable, new: str) -> None:
        old = var.name
        if new == old:
            return
        var.name = new
        for v in self.vars:
            if v.is_expr:
                v.expr = rename_in_expression(v.expr, old, new)
            if v.heat_y == old:
                v.heat_y = new
            if v.split == old:
                v.split = new
            if v.only == old:
                v.only = new

    def remove_current(self) -> None:
        row = self.table.currentRow()
        if 0 <= row < len(self.vars):
            del self.vars[row]
            self._rebuild()
            self.changed.emit()

    def move_current(self, delta: int) -> None:
        row = self.table.currentRow()
        new = row + delta
        if 0 <= row < len(self.vars) and 0 <= new < len(self.vars):
            self.vars[row], self.vars[new] = self.vars[new], self.vars[row]
            self._rebuild()
            self.table.selectRow(new)
            self.changed.emit()

    def _relayout(self, place) -> None:
        for i, v in enumerate(v for v in self.vars if v.role == "y"):
            v.row, v.col = place(i)
        for v in self.vars:
            if v.role == "x":
                v.col = 1
        self.active_col = max(self.columns(), default=1)
        self._rebuild()
        self.changed.emit()

    def all_in_one(self) -> None:
        self._relayout(lambda i: (1, 1))

    def stack(self) -> None:
        self._relayout(lambda i: (i + 1, 1))

    def side_by_side(self) -> None:
        self._relayout(lambda i: (1, i + 1))

    def clear(self) -> None:
        self.vars.clear()
        self.active_col = 1
        self._rebuild()
        self.changed.emit()

    # ---------------------------------------------------------------- view
    def show_results(self, current: dict[str, Any], all_results: list[tuple[str, dict]]) -> None:
        """current: values for the file selected in the tree; all_results: every included file."""
        self.table.blockSignals(True)
        n = len(all_results)
        for row, var in enumerate(self.vars):
            item = self.table.item(row, COL_RES)
            if item is None:
                continue
            val = current.get(var.name)
            failed = [(lbl, vals[var.name]) for lbl, vals in all_results
                      if isinstance(vals.get(var.name), Exception) and not isinstance(vals.get(var.name), QUIET)]
            quiet = isinstance(val, QUIET)
            if quiet:
                text = "(not used by the figure)" if isinstance(val, NotComputed) else "(not kept in memory)"
                tip = (f"{val}.\nSettings -> Memory: 'Compute only what the figure uses' / 'Keep intermediate "
                       "results in memory'.")
                bad = False
            elif isinstance(val, Exception):
                text, tip, bad = f"⚠ {type(val).__name__}", f"{type(val).__name__}: {val}", True
            else:
                text, tip, bad = describe_short(val), "", False
            if failed and n > 1:
                text += f"  (⚠ {len(failed)}/{n} files)"
                tip += ("\n\n" if tip else "") + "\n".join(
                    f"{lbl}: {type(e).__name__}: {e}" for lbl, e in failed[:15])
                bad = True
            item.setText(text)
            item.setToolTip(tip)
            item.setForeground(QBrush(QColor(error_color())) if bad else
                               self.palette().placeholderText() if quiet else self.palette().text())
        self.table.blockSignals(False)

    def _rebuild(self) -> None:
        self.table.blockSignals(True)
        for r in range(self.table.rowCount()):  # Qt deletes replaced widgets later; hide now
            for c in range(self.table.columnCount()):
                if (w := self.table.cellWidget(r, c)) is not None:
                    w.hide()
        self.table.setRowCount(len(self.vars))
        layout_names = self._layout_names()
        self.table.setHorizontalHeaderLabels(
            [*HEADERS[:COL_ROW], "Subplot", "Y axis", *HEADERS[COL_COL + 1:]] if layout_names else HEADERS)
        for row, var in enumerate(self.vars):
            name_item = QTableWidgetItem(var.name)
            name_item.setToolTip("Double-click to rename")
            def_item = QTableWidgetItem(var.expr if var.is_expr else "file: " + var.definition())
            def_item.setFlags(def_item.flags() & ~Qt.ItemIsEditable)
            def_item.setToolTip("Double-click to edit" if var.is_expr else var.definition())
            res_item = QTableWidgetItem("")
            res_item.setFlags(res_item.flags() & ~Qt.ItemIsEditable)
            leg_item = QTableWidgetItem(var.label)
            leg_item.setToolTip(LEGEND_TIP)
            if var.role != "y":
                leg_item.setFlags(leg_item.flags() & ~Qt.ItemIsEditable & ~Qt.ItemIsEnabled)
            self.table.setItem(row, COL_LEG, leg_item)
            self.table.setItem(row, COL_NAME, name_item)
            self.table.setItem(row, COL_DEF, def_item)
            self.table.setItem(row, COL_RES, res_item)

            role = QComboBox()
            role.addItems([ROLE_LABELS[k] for k in ROLE_KEYS])
            role.setCurrentIndex(ROLE_KEYS.index(var.role))
            role.setToolTip(ROLE_TIP)
            role.currentIndexChanged.connect(lambda i, v=var: self._on_role(v, ROLE_KEYS[i]))
            self.table.setCellWidget(row, COL_ROLE, role)

            if layout_names:  # free layout: subplot by name, and which y axis
                cell = QComboBox()
                options = ([("(all subplots)", "")] if var.role == "x" else []) + [(n, n) for n in layout_names]
                if var.role == "x" and "," in var.cell:  # one X for several subplots
                    options.append((var.cell.replace(",", ", "), var.cell))
                if var.role == "x" and len(layout_names) > 1:
                    options.append(("Several subplots…", MULTI))
                for label, _ in options:
                    cell.addItem(label)
                keys_ = [k for _, k in options]
                current_cell = var.cell if (var.cell in layout_names or "," in var.cell) else (
                    "" if var.role == "x" else layout_names[0])
                cell.setCurrentIndex(keys_.index(current_cell) if current_cell in keys_ else 0)
                cell.setEnabled(var.role in ("x", "y"))
                cell.setToolTip("The subplot (Figure → Layout…). For an X: the subplots it is the x of "
                                "(all: every subplot without its own X; Several subplots…: pick them). "
                                "Several variables can be X, each for its own subplots.")
                cell.currentIndexChanged.connect(lambda i, v=var, k=keys_: self._on_cell(v, k[i]))
                self.table.setCellWidget(row, COL_ROW, cell)
                side = QComboBox()
                side.addItems(["left", "right"])
                side.setCurrentIndex(1 if var.axis == "right" else 0)
                side.setEnabled(var.role == "y")
                side.setToolTip("Y axis: left, or a second axis on the right with its own scale")
                side.currentIndexChanged.connect(lambda i, v=var: self._on_axis(v, "right" if i else "left"))
                self.table.setCellWidget(row, COL_COL, side)
            else:
                for col, attr, enabled in ((COL_ROW, "row", var.role == "y"),
                                           (COL_COL, "col", var.role in ("x", "y"))):
                    spin = QSpinBox()
                    spin.setRange(1, 20)
                    spin.setValue(getattr(var, attr))
                    spin.setEnabled(enabled)
                    spin.valueChanged.connect(lambda n, v=var, a=attr: self._on_position(v, a, n))
                    self.table.setCellWidget(row, col, spin)

            style = QComboBox()
            choices = self._style_choices(var)
            for label, _ in choices:
                style.addItem(label)
            current = (var.display, var.heat_y if var.display in ("lines", "heatmap", "heatmap_proj") else "")
            if current[0] == "lines" and current[1]:  # (older setups: "Heatmap, y = ..." was this)
                current = ("heatmap", current[1])
            keys = [k for _, k in choices]
            style.setCurrentIndex(keys.index(current) if current in keys else 0)
            style.setEnabled(var.role == "y")
            style.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            style.setMinimumContentsLength(11)
            style.view().setMinimumWidth(style.view().sizeHintForColumn(0) + 30)
            style.setToolTip(STYLE_TIP)
            style.currentIndexChanged.connect(lambda i, v=var, k=keys: self._on_display(v, *k[i]))
            self.table.setCellWidget(row, COL_STYLE, style)

            layer = _LayerSpin()
            layer.setRange(-20, 20)
            layer.setValue(var.layer)
            layer.setEnabled(var.role == "y")
            layer.setToolTip(LAYER_TIP)
            layer.valueChanged.connect(lambda n, v=var: self._on_layer(v, n))
            self.table.setCellWidget(row, COL_LAYER, layer)
        self.table.blockSignals(False)
        self.hint.setVisible(not self.vars)
        self.message.clear()

    def _on_layer(self, var: Variable, n: int) -> None:
        var.layer = int(n)
        self.changed.emit()

    def _row_menu(self, pos) -> None:
        """Right-click on a variable: (older setups) remove its former Files setting -
        split into panels / only some files; groups are now made with Layout -> repeat
        per group, selections with expressions (fmean(y, by=...), where(...), ...)."""
        row = self.table.rowAt(pos.y())
        if not 0 <= row < len(self.vars):
            return
        var = self.vars[row]
        menu = QMenu(self)
        for attr, text in (("split", "split into panels by"), ("only", "only files where")):
            value = getattr(var, attr)
            if value:
                menu.addAction(f"Remove the old setting: {text} {value}").triggered.connect(
                    lambda _=False, v=var, a=attr: self._clear_old(v, a))
        if menu.isEmpty():
            return
        menu.exec(self.table.viewport().mapToGlobal(pos))

    def _clear_old(self, var: Variable, attr: str) -> None:
        setattr(var, attr, "")
        QTimer.singleShot(0, self._rebuild)
        self.changed.emit()

    def _on_role(self, var: Variable, role: str) -> None:
        self._assign_role(var, role)
        QTimer.singleShot(0, self._rebuild)  # don't delete the combo inside its own signal
        self.changed.emit()

    def _layout_names(self) -> list[str]:
        """Subplot names of the figure's free layout (empty: the Row/Col grid is used)."""
        from ..layout import LayoutError, is_active, names
        spec = self.layout_provider() if self.layout_provider is not None else None
        if not is_active(spec):
            return []
        try:
            return names(spec)
        except LayoutError:
            return []

    def _on_cell(self, var: Variable, cell: str) -> None:
        if cell == MULTI:
            picked = self._pick_subplots(var)
            QTimer.singleShot(0, self._rebuild)
            if picked is None:
                return
            cell = ",".join(picked)
        var.cell = cell
        if var.role == "x":  # a subplot has one X: taken from the other X variables
            mine = set(_cells(var))
            for v in self.vars:
                if v is not var and v.role == "x" and _cells(v) and mine:
                    rest = [c for c in _cells(v) if c not in mine]
                    if len(rest) != len(_cells(v)):
                        if rest:
                            v.cell = ",".join(rest)
                        else:
                            v.role = "none"
                        QTimer.singleShot(0, self._rebuild)
        self.changed.emit()

    def _pick_subplots(self, var: Variable):
        """The subplots an X is for: checkboxes. Returns the names, or None (cancelled)."""
        from PySide6.QtWidgets import QCheckBox, QDialog, QDialogButtonBox, QLabel, QVBoxLayout
        names = self._layout_names()
        dlg = QDialog(self)
        dlg.setWindowTitle(f"{var.name}: x of which subplots?")
        lay = QVBoxLayout(dlg)
        lay.addWidget(QLabel(f"<b>{var.name}</b> is the x of these subplots<br>"
                             "(a subplot taken from another X no longer uses that one):"))
        others = {c: v.name for v in self.vars if v is not var and v.role == "x" for c in _cells(v)}
        mine = set(_cells(var))
        boxes = []
        for n in names:
            box = QCheckBox(n + (f"   (now: {others[n]})" if n in others else ""))
            box.setChecked(n in mine)
            lay.addWidget(box)
            boxes.append((n, box))
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        lay.addWidget(bb)
        if dlg.exec() != QDialog.Accepted:
            return None
        picked = [n for n, b in boxes if b.isChecked()]
        return picked or None

    def _on_axis(self, var: Variable, axis: str) -> None:
        var.axis = axis
        self.changed.emit()

    def _on_position(self, var: Variable, attr: str, n: int) -> None:
        setattr(var, attr, n)
        if attr == "col" and var.role == "y":
            self.active_col = n
        self.changed.emit()

    def _style_choices(self, var: Variable) -> list[tuple[str, tuple[str, str]]]:
        """(label, (display, heat_y)) entries for the Style combo of `var`."""
        choices = [("Lines / heatmap", ("lines", "")), ("Lines", ("line", "")), ("Heatmap", ("heatmap", ""))]
        names = [v.name for v in self.vars if v is not var and v.role != "x"]
        if var.heat_y and var.heat_y not in names:
            names.append(var.heat_y)
        choices += [(f"Heatmap, y = {n}" + (" (missing)" if all(v.name != n for v in self.vars) else ""),
                     ("heatmap", n)) for n in names]
        heat_y = var.heat_y if var.display in ("lines", "heatmap", "heatmap_proj") else ""
        choices.append(("Heatmap + projections" + (f", y = {heat_y}" if heat_y else ""), ("heatmap_proj", heat_y)))
        choices += [("Vertical lines (x = value)", ("vlines", "")), ("Horizontal lines (y = value)", ("hlines", ""))]
        return choices

    def _on_display(self, var: Variable, display: str, heat_y: str = "") -> None:
        var.display = display
        var.heat_y = heat_y
        self.changed.emit()

    def _on_double_click(self, row: int, col: int) -> None:
        if col == COL_DEF and 0 <= row < len(self.vars) and self.vars[row].is_expr:
            self._edit_expression(self.vars[row])

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        if item.column() == COL_LEG and 0 <= item.row() < len(self.vars):
            var = self.vars[item.row()]
            if item.text() != var.label:
                var.label = item.text()
                self.changed.emit()
            return
        if item.column() != COL_NAME or not (0 <= item.row() < len(self.vars)):
            return
        var = self.vars[item.row()]
        new = item.text().strip()
        if new == var.name:
            return
        if not self._is_free_name(new, ignore=var):
            self.table.blockSignals(True)
            item.setText(var.name)
            self.table.blockSignals(False)
            self.message.setText(f"'{new}' is not a valid, unused Python name.")
            return
        self._rename(var, new)
        QTimer.singleShot(0, self._rebuild)
        self.changed.emit()
