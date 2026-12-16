"""Figure -> Layout...: a free subplot layout as a small text grid (layout.py)."""

import copy

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit,
    QPushButton, QSpinBox, QSplitter, QTableWidget, QVBoxLayout, QWidget,
)

from .. import layout
from ..render import LEGEND_CHOICES
from .theme import error_color

COLUMNS = [  # (property, header, kind, tooltip)
    ("title", "Title", "text", "Title above the subplot"),
    ("xlabel", "X label", "text", "Instead of the X variable's name"),
    ("ylabel", "Y label", "text", "Instead of the variables' names"),
    ("lines", "Lines", "text", "Lines over the subplot, separated by ';':\n"
     "  x = 5   vertical (also a list: x = [1, 2], or a variable: x = f0)\n"
     "  y = 0   horizontal\n"
     "  line(x0, y0, x1, y1)  endless line through two points;  slope(x0, y0, m)\n"
     "  seg(x0, y0, x1, y1)  a segment;  xspan(x0, x1) / yspan(y0, y1)  a shaded band\n"
     "Optional style in brackets and a legend label in quotes:  x = f0 [C3--] \"resonance\"\n"
     "Variables with one value for the subplot's files (gparam, fmean per group, ...) give\n"
     "that value - in a copy per group, the group's; a number per file: a line at each value."),
    ("legend", "Legend", "choice", "auto: as the figure's Legend option (when it helps and is not too long)\n"
     "on: always (also one entry); off: never; outside: right of the plot.\n"
     "What a line is called: Plot setup -> Legend (e.g. mean, f1 = {f1:g})"),
    ("xmin", "X min", "num", "Empty: automatic"),
    ("xmax", "X max", "num", "Empty: automatic"),
    ("ymin", "Y min", "num", "Empty: automatic"),
    ("ymax", "Y max", "num", "Empty: automatic"),
    ("logx", "log x", "bool", "Logarithmic x axis"),
    ("logy", "log y", "bool", "Logarithmic y axis"),
    ("equal", "equal", "bool", "Equal scale on x and y (e.g. images, x-y plots)"),
    ("sharex", "share x", "text", "Group name: subplots with the same name share the x range"),
    ("sharey", "share y", "text", "Group name: subplots with the same name share the y range"),
    ("ylabel_right", "Right label", "text", "Label of the second y axis (variables set to Y axis: right)"),
    ("ymin_right", "Right min", "num", "Second y axis: empty = automatic"),
    ("ymax_right", "Right max", "num", "Second y axis: empty = automatic"),
    ("logy_right", "Right log", "bool", "Second y axis logarithmic"),
    ("xticks", "X ticks", "num", "About how many x tick labels (empty: automatic, fitted to the room)"),
    ("yticks", "Y ticks", "num", "About how many y tick labels (empty: automatic)"),
    ("xrot", "X rot", "num", "Rotate the x tick labels by this many degrees (e.g. 30)"),
]

HELP = (
    "One name per subplot; repeat a name to make it span cells (they must form a rectangle); "
    "<b>.</b> = empty cell, and a shorter row ends with empty cells (<code>A B</code> / <code>C</code>); "
    "a subplot without variables is left empty too. Split a subplot into its own grid with a line like "
    "<code>C = c1 c2 / c3 c3</code> (rows separated by /). In the Plot setup, every Y then gets a "
    "<b>Subplot</b> and a <b>Y axis</b> (left / right) instead of Row and Col. "
    "Empty grid: the usual Row/Col layout."
)
REPEAT_HELP = (
    "<b>Repeat per group</b>: the <b>whole layout</b> \u2013 or one split subplot (a line "
    "<code>G = a b / c c</code>) \u2013 drawn once for every group of files with the same value of a variable: "
    "the groups outside, the subplots inside each copy, every copy with only its group's files."
)
ARRANGE_KEYS = list(layout.ARRANGEMENTS)


class LayoutDialog(QDialog):
    """Edits a layout dict (layout.py); `applied(spec)` is called by Apply / OK."""

    def __init__(self, spec: dict, variables, applied, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Subplot layout")
        self.resize(1100, 720)
        self.spec = copy.deepcopy(spec) if spec else {"grid": "", "heights": "", "widths": "", "subplots": {}}
        self.variables = variables
        self.applied = applied
        mono = QFontDatabase.systemFont(QFontDatabase.FixedFont)

        info = QLabel(HELP)
        info.setWordWrap(True)
        self.grid_edit = QPlainTextEdit(self.spec.get("grid", ""))
        self.grid_edit.setFont(mono)
        self.grid_edit.setPlaceholderText("A A B\nA A C\nD D D")
        self.heights = QLineEdit(self.spec.get("heights", ""))
        self.heights.setPlaceholderText("e.g. 2 1 1 (one per row; empty = equal)")
        self.widths = QLineEdit(self.spec.get("widths", ""))
        self.widths.setPlaceholderText("e.g. 3 1 (one per column; empty = equal)")
        form = QFormLayout()
        form.addRow("Row heights:", self.heights)
        form.addRow("Column widths:", self.widths)
        self.message = QLabel()
        self.message.setStyleSheet(f"color: {error_color()};")
        self.message.setWordWrap(True)
        from_rc = QPushButton("From Row/Col")
        from_rc.setToolTip("Start from the current Row/Col arrangement (subplots named A, B, ...) "
                           "and put every variable into its subplot")
        from_rc.clicked.connect(self._from_rows_cols)
        clear = QPushButton("Use Row/Col")
        clear.setToolTip("Remove the free layout (the grid is emptied)")
        clear.clicked.connect(lambda: self.grid_edit.setPlainText(""))
        buttons_row = QHBoxLayout()
        buttons_row.addWidget(from_rc)
        buttons_row.addWidget(clear)
        buttons_row.addStretch(1)

        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.addWidget(info)
        lv.addWidget(self.grid_edit, 1)
        lv.addLayout(form)
        lv.addLayout(buttons_row)
        repeat_info = QLabel(REPEAT_HELP)
        repeat_info.setWordWrap(True)
        self.repeat_table = QTableWidget(0, 6)
        self.repeat_table.setHorizontalHeaderLabels(["What", "Repeat per group of", "Copies", "Columns",
                                                     "Title of the whole block", "Separate figures"])
        self.repeat_table.horizontalHeaderItem(5).setToolTip(
            "The whole layout repeated per group: every copy as a figure of its own, drawn in parallel by\n"
            "several figure processes (much faster with many copies), each with its own zoom and pan.\n"
            "Not shared between the copies then: axis ranges and the colour bar.\n"
            "(Needs Settings -> Draw figures in a separate process.)")
        self.repeat_table.horizontalHeaderItem(4).setToolTip(
            "A title over the whole block (each copy of it) or the whole layout - also with values:\n"
            "{group} = the copy's group (e.g. f1 = 145000), {n} = its number of files, and any variable\n"
            "with one value for the copy's files, e.g.  resonance at {f1/1e3:.1f} kHz  ({n} sweeps)")
        self.repeat_table.horizontalHeaderItem(1).setToolTip(
            "A variable with one value per file (e.g. a frequency). Empty: not repeated.")
        self.repeat_table.horizontalHeaderItem(3).setToolTip("For 'in a grid': columns (0 = automatic)")
        self.repeat_table.verticalHeader().hide()
        self.repeat_table.setMaximumHeight(130)
        lv.addWidget(repeat_info)
        lv.addWidget(self.repeat_table)
        lv.addWidget(self.message)

        self.preview_fig = Figure(figsize=(4, 3), layout="constrained")
        self.preview = FigureCanvasQTAgg(self.preview_fig)
        self.preview.setToolTip("Click a subplot to edit its settings below")
        self.preview.mpl_connect("button_press_event", self._on_preview_click)
        top = QSplitter(Qt.Horizontal)
        top.addWidget(left)
        top.addWidget(self.preview)
        top.setSizes([520, 520])

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels([c[1] for c in COLUMNS])
        for k, c in enumerate(COLUMNS):
            self.table.horizontalHeaderItem(k).setToolTip(c[3])

        box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Apply | QDialogButtonBox.Cancel)
        box.accepted.connect(self._ok)
        box.rejected.connect(self.reject)
        box.button(QDialogButtonBox.Apply).clicked.connect(self._apply)

        main = QSplitter(Qt.Vertical)
        main.addWidget(top)
        main.addWidget(self.table)
        main.setSizes([420, 260])
        lay = QVBoxLayout(self)
        lay.addWidget(main, 1)
        lay.addWidget(QLabel("Per subplot (names from the grid; empty fields = automatic):"))
        lay.addWidget(box)

        self._timer = QTimer(self, singleShot=True, interval=200, timeout=self._refresh)
        for w in (self.grid_edit, self.heights, self.widths):
            w.textChanged.connect(lambda *_: self._timer.start())
        self._rows: list[str] = []
        self._blocks: list[str] = []
        self._refresh()

    # ------------------------------------------------------------- editing
    def _collect_table(self) -> None:
        subs = self.spec.setdefault("subplots", {})
        for r, name in enumerate(self._rows):
            props = subs.setdefault(name, {})
            for k, (key, _h, kind, _t) in enumerate(COLUMNS):
                w = self.table.cellWidget(r, k)
                if w is None:
                    continue
                value = w.isChecked() if kind == "bool" else w.currentText() if kind == "choice" else w.text().strip()
                if value in ("", False) or (kind == "choice" and value == "auto"):
                    props.pop(key, None)
                else:
                    props[key] = value

    def _collect_repeats(self) -> None:
        reps = self.spec.setdefault("repeat", {})
        titles = self.spec.setdefault("titles", {})
        for r, name in enumerate(self._blocks):
            t = self.repeat_table.cellWidget(r, 4)
            if t is not None:
                if t.text().strip():
                    titles[name] = t.text().strip()
                else:
                    titles.pop(name, None)
            by = self.repeat_table.cellWidget(r, 1)
            if by is None:
                continue
            text = by.currentText().strip()
            if text:
                reps[name] = {"by": text, "arrange": ARRANGE_KEYS[self.repeat_table.cellWidget(r, 2).currentIndex()],
                              "ncols": self.repeat_table.cellWidget(r, 3).value()}
                sep = self.repeat_table.cellWidget(r, 5)
                if isinstance(sep, QCheckBox) and sep.isChecked():
                    reps[name]["separate"] = True
            else:
                reps.pop(name, None)

    def _fill_repeats(self, blocks) -> None:
        self._blocks = list(blocks)
        reps = self.spec.get("repeat", {}) or {}
        names = [v.name for v in self.variables]
        self.repeat_table.setRowCount(len(blocks))
        for r, name in enumerate(blocks):
            rr = reps.get(name, {}) or {}
            label = QLabel(" (whole layout)" if name == layout.ALL else f" {name}")
            by = QComboBox()
            by.setEditable(True)
            by.addItems([""] + names)
            by.setCurrentText(str(rr.get("by", "")))
            arrange = QComboBox()
            arrange.addItems(list(layout.ARRANGEMENTS.values()))
            arrange.setCurrentIndex(ARRANGE_KEYS.index(rr["arrange"]) if rr.get("arrange") in ARRANGE_KEYS else 0)
            ncols = QSpinBox()
            ncols.setRange(0, 50)
            ncols.setValue(int(rr.get("ncols", 0) or 0))
            for w in (by, arrange):
                w.currentIndexChanged.connect(lambda *_: self._timer.start())
            by.editTextChanged.connect(lambda *_: self._timer.start())
            title = QLineEdit(str((self.spec.get("titles") or {}).get(name, "")))
            title.setPlaceholderText("{group}" if name != layout.ALL else "a title over everything")
            title.textChanged.connect(lambda *_: self._timer.start())
            widgets = [label, by, arrange, ncols, title]
            if name == layout.ALL:
                sep = QCheckBox()
                sep.setChecked(bool(rr.get("separate")))
                sep.setToolTip(self.repeat_table.horizontalHeaderItem(5).toolTip())
                widgets.append(sep)
            for c, w in enumerate(widgets):
                self.repeat_table.setCellWidget(r, c, w)
        self.repeat_table.resizeColumnsToContents()

    def _refresh(self) -> None:
        self._collect_table()
        self._collect_repeats()
        self.spec["grid"] = self.grid_edit.toPlainText()
        self.spec["heights"] = self.heights.text()
        self.spec["widths"] = self.widths.text()
        self.preview_fig.clear()
        names = []
        self.message.clear()
        if layout.is_active(self.spec):
            try:
                names = layout.names(self.spec)
                blocks = [layout.ALL] + layout.blocks(self.spec)
                if blocks != self._blocks:
                    self._fill_repeats(blocks)
                reps = layout.repeats(self.spec)
                counts = {b: (2, r["arrange"], r["ncols"]) for b, r in reps.items()}  # preview: two copies
                titles = {b: t for b, t in (self.spec.get("titles") or {}).items() if str(t or "").strip()}
                titled = {b for b in titles if b != layout.ALL or b in reps}
                inst = layout.instances(self.preview_fig, self.spec, counts, titled=titled)
                for key in [k for k in inst if isinstance(k, tuple)]:
                    for sub, _ins in inst.pop(key):
                        sub.set_facecolor("#f6f6f6")
                        sub.suptitle(titles.get(key[1], ""), fontsize=7, color="0.3")
                if layout.ALL in titles and layout.ALL not in titled:
                    self.preview_fig.suptitle(titles[layout.ALL], fontsize=7, color="0.3")
                for name in names:
                    for slot, ins, _top in inst.get(name, []):
                        ax = layout.figure_of(slot, self.preview_fig).add_subplot(slot)
                        ax._npyviewer_name = name
                        ax.set_xticks([])
                        ax.set_yticks([])
                        count = sum(1 for v in self.variables if v.role == "y" and v.cell == name)
                        title = self.spec.get("subplots", {}).get(name, {}).get("title", "")
                        copy_note = ""
                        if ins is not None:
                            copy_note = f"\n(group {ins[1] + 1}{', …' if ins[1] else ''})"
                            ax.set_facecolor("#eef3fb")
                        ax.text(0.5, 0.5, name + (f"\n{title}" if title else "") +
                                (f"\n{count} variable(s)" if count else "") + copy_note,
                                ha="center", va="center", transform=ax.transAxes, fontsize="small")
            except layout.LayoutError as e:
                self.message.setText(str(e))
                names = []
        else:
            self.preview_fig.text(0.5, 0.5, "(no free layout: Row/Col)", ha="center", va="center", color="0.5")
        self.preview.draw_idle()
        if names != self._rows:
            self._fill_table(names)

    def _on_preview_click(self, event) -> None:
        name = getattr(event.inaxes, "_npyviewer_name", None)
        if name in self._rows:
            row = self._rows.index(name)
            self.table.selectRow(row)
            widget = self.table.cellWidget(row, 0)
            if widget is not None:
                widget.setFocus()

    def _fill_table(self, names) -> None:
        self._rows = list(names)
        self.table.setRowCount(len(names))
        self.table.setVerticalHeaderLabels(names)
        subs = self.spec.setdefault("subplots", {})
        for r, name in enumerate(names):
            props = subs.get(name, {})
            for k, (key, _h, kind, tip) in enumerate(COLUMNS):
                if kind == "bool":
                    w = QCheckBox()
                    w.setChecked(bool(props.get(key)))
                elif kind == "choice":
                    w = QComboBox()
                    w.addItems(list(LEGEND_CHOICES))
                    w.setCurrentText(str(props.get(key, "auto") or "auto"))
                else:
                    w = QLineEdit(str(props.get(key, "")))
                    if kind == "num":
                        w.setPlaceholderText("auto")
                w.setToolTip(tip)
                self.table.setCellWidget(r, k, w)
        self.table.resizeColumnsToContents()

    def _from_rows_cols(self) -> None:
        text = layout.from_rows_cols(self.variables)
        for v in self.variables:
            if v.role == "y":
                v.cell = layout.cell_of(self.variables, v.row, v.col, None)
        ys = [v for v in self.variables if v.role == "y"]
        xs = [v for v in self.variables if v.role == "x"]
        if len(xs) > 1:  # one X per column: it belongs to that column's subplots
            for x in xs:
                x.cell = ",".join(dict.fromkeys(layout.cell_of(self.variables, v.row, v.col, None)
                                                for v in ys if v.col == x.col))
        self.grid_edit.setPlainText(text)

    def result_spec(self) -> dict:
        self._collect_table()
        self._collect_repeats()
        self.spec["grid"] = self.grid_edit.toPlainText()
        self.spec["heights"] = self.heights.text()
        self.spec["widths"] = self.widths.text()
        if layout.is_active(self.spec):
            keep = set(layout.names(self.spec))
            self.spec["subplots"] = {k: v for k, v in self.spec.get("subplots", {}).items() if k in keep and v}
            blocks = set(layout.blocks(self.spec)) | {layout.ALL}
            self.spec["repeat"] = {k: v for k, v in (self.spec.get("repeat") or {}).items() if k in blocks}
            self.spec["titles"] = {k: v for k, v in (self.spec.get("titles") or {}).items() if k in blocks and v}
        return copy.deepcopy(self.spec)

    def _apply(self) -> bool:
        try:
            spec = self.result_spec()
        except layout.LayoutError as e:
            self.message.setText(str(e))
            return False
        self.applied(spec)
        return True

    def _ok(self) -> None:
        if self._apply():
            self.accept()
