"""The Figure tab: options bar + matplotlib canvas. Drawing lives in render.py."""

import json
from dataclasses import asdict, fields
from typing import Any

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import QSettings, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QPushButton, QSizePolicy, QToolButton, QVBoxLayout, QWidget,
)

from ..plotspec import Variable
from .flow_layout import FlowLayout, labelled
from ..render import (
    AGG_GRID_MODES, COMPLEX_MODES, FILE_COLOR_MODES, HEAT_DUPLICATE_MODES, HEAT_ROW_MODES, STYLES, PlotOptions,
    all_colormaps, render,
)


class FigureView(QWidget):
    exportRequested = Signal()
    helpRequested = Signal(str)  # help topic id

    def __init__(self, parent=None):
        super().__init__(parent)
        self._vars: list[Variable] = []
        self._results: list[tuple[str, dict[str, Any]]] = []
        self._prepared: dict | None = None  # averaged curves computed in the background
        self.options_handler = None  # set by the main window
        self._dirty = True

        self.figure = Figure(layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setFocusPolicy(Qt.ClickFocus)  # matplotlib keys (p, o, h, ...) after a click
        self.toolbar = NavigationToolbar2QT(self.canvas, self)

        self.grid = QCheckBox("Grid", checked=True)
        self.legend = QCheckBox("Legend", checked=True)
        self.logx = QCheckBox("log x")
        self.logy = QCheckBox("log y")
        self.style = QComboBox()
        self.style.addItems(STYLES)
        self.complex_mode = QComboBox()
        self.complex_mode.addItems(COMPLEX_MODES)
        self.complex_mode.setToolTip("How to show complex data")

        self.cmap = QComboBox()
        self.cmap.addItems(all_colormaps())
        self.cmap.setCurrentText("viridis")
        self.cmap.setMaxVisibleItems(25)
        self.cmap.setToolTip("Colormap for heatmaps and for colouring lines by file")
        self.cmap_reverse = QCheckBox("reverse")
        self.file_colors = QComboBox()
        self.file_colors.addItems(FILE_COLOR_MODES)
        self.file_colors.setToolTip(
            "Line colours when several files are plotted.\n"
            "Auto: colour cycle up to 10 files, colormap above that."
        )
        self.robust = QCheckBox("robust limits")
        self.robust.setToolTip("Heatmap colour limits from the 2nd–98th percentile (ignores outliers)")
        self.log_color = QCheckBox("log colour")
        self.share_x_all = QCheckBox("Share all x")
        self.share_x_all.setToolTip("One x range for every subplot: zooming or panning one moves all.\n"
                                    "Off: x is shared only within each column.")
        self.share_y_all = QCheckBox("Share all y")
        self.share_y_all.setToolTip("One y range for every subplot: zooming or panning one moves all.")
        self.heat_rows = QComboBox()
        self.heat_rows.addItems(HEAT_ROW_MODES)
        self.heat_rows.setToolTip(
            "Heatmap rows placed at a value per file (e.g. temperature):\n"
            "Fill gaps: each row stretches to meet its neighbours.\n"
            "Equal height: all rows equally thick, empty space where no value was measured."
        )

        self.heat_duplicates = QComboBox()
        self.heat_duplicates.addItems(HEAT_DUPLICATE_MODES)
        self.heat_duplicates.setToolTip(
            "Heatmap rows of files with the same y value (e.g. the same temperature):\n"
            "Split row: the strip is shared, every file stays visible\n"
            "Average / Median: combined into one row (other x grids are interpolated\n"
            "    onto the first file's x)\n"
            "First file / Last file: only that one is shown (in the order of the tree)"
        )

        self.agg_grid = QComboBox()
        self.agg_grid.addItems(AGG_GRID_MODES)
        self.agg_grid.setToolTip(
            "How 'Mean / Median / ... of files' combine files whose x values differ:\n"
            "x of first file: everything is interpolated onto the first file's x\n"
            "each x grid separately: files with identical x are averaged together,\n"
            "    every distinct x grid gives its own line\n"
            "common x (full range): a common x over all files' ranges, as fine as the\n"
            "    finest file; each file counts only where it has data\n"
            "common x (overlap): the same, only where all files have data\n"
            "x bins: no interpolation - all points of all files are averaged in x bins\n"
            "    about one point spacing wide (good for scattered x)")

        self._checks = {"grid": self.grid, "legend": self.legend, "logx": self.logx,
                        "logy": self.logy, "cmap_reverse": self.cmap_reverse,
                        "robust": self.robust, "log_color": self.log_color,
                        "share_x_all": self.share_x_all, "share_y_all": self.share_y_all}
        self._combos = {"style": self.style, "complex_mode": self.complex_mode, "cmap": self.cmap,
                        "file_colors": self.file_colors, "heat_rows": self.heat_rows,
                        "heat_duplicates": self.heat_duplicates, "agg_grid": self.agg_grid}
        self._restore_options()
        for w in self._checks.values():
            w.toggled.connect(self._on_option_changed)
        for w in self._combos.values():
            w.currentIndexChanged.connect(self._on_option_changed)

        self.export_button = QPushButton("Export script…")
        self.export_button.setToolTip(
            "Save a standalone Python script that loads the files and draws this figure\n"
            "with plain matplotlib - a starting point for fine-tuning.")
        self.export_button.clicked.connect(self.exportRequested)
        help_button = QToolButton()
        help_button.setText("?")
        help_button.setAutoRaise(True)
        help_button.setToolTip("Help: figure options")
        help_button.clicked.connect(lambda: self.helpRequested.emit("options"))

        # options wrap onto more lines when the window is narrow
        options = QWidget()
        policy = QSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
        policy.setHeightForWidth(True)
        options.setSizePolicy(policy)
        flow = FlowLayout(options, spacing=8)
        for w in (self.toolbar, self.export_button, self.grid, self.legend, self.logx, self.logy,
                  self.share_x_all, self.share_y_all, self.style, self.complex_mode,
                  labelled("Colormap:", self.cmap), self.cmap_reverse, self.robust, self.log_color,
                  labelled("Heatmap rows:", self.heat_rows), labelled("Same y:", self.heat_duplicates),
                  labelled("File colours:", self.file_colors), labelled("Average on:", self.agg_grid),
                  help_button):
            flow.addWidget(w)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(options)
        layout.addWidget(self.canvas, 1)

    def options(self) -> PlotOptions:
        return PlotOptions(
            grid=self.grid.isChecked(),
            legend=self.legend.isChecked(),
            logx=self.logx.isChecked(),
            logy=self.logy.isChecked(),
            style=self.style.currentText(),
            complex_mode=self.complex_mode.currentText(),
            cmap=self.cmap.currentText(),
            cmap_reverse=self.cmap_reverse.isChecked(),
            file_colors=self.file_colors.currentText(),
            robust=self.robust.isChecked(),
            log_color=self.log_color.isChecked(),
            heat_rows=self.heat_rows.currentText(),
            heat_duplicates=self.heat_duplicates.currentText(),
            share_x_all=self.share_x_all.isChecked(),
            share_y_all=self.share_y_all.isChecked(),
            agg_grid=self.agg_grid.currentText(),
        )

    # The options are remembered between sessions.
    def _on_option_changed(self, *_):
        QSettings().setValue("figure/options", json.dumps(asdict(self.options())))
        if self.options_handler is not None:  # main window: averages may need recomputing
            self.options_handler()
        else:
            self.redraw()

    def _restore_options(self) -> None:
        try:
            saved = json.loads(QSettings().value("figure/options", "{}", type=str))
        except (TypeError, ValueError):
            return
        if isinstance(saved, dict):
            self._set_options(saved)

    def _set_options(self, saved: dict) -> None:
        known = {f.name for f in fields(PlotOptions)}
        for key, value in saved.items():
            if key not in known:
                continue
            if key in self._checks:
                self._checks[key].setChecked(bool(value))
            elif key in self._combos and self._combos[key].findText(str(value)) >= 0:
                self._combos[key].setCurrentText(str(value))

    def options_dict(self) -> dict:
        return asdict(self.options())

    def apply_options(self, saved: dict) -> None:
        """Set all options at once (e.g. from a saved figure), then redraw once."""
        widgets = list(self._checks.values()) + list(self._combos.values())
        for w in widgets:
            w.blockSignals(True)
        try:
            self._set_options(saved)
        finally:
            for w in widgets:
                w.blockSignals(False)
        self._on_option_changed()

    def set_content(self, variables: list[Variable], results, prepared: dict | None = None) -> None:
        self._vars = [Variable(**v.__dict__) for v in variables]  # snapshot
        self._results = results
        self._prepared = prepared
        self._dirty = True
        if self.isVisible():
            self.redraw()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._dirty:
            self.redraw()

    def redraw(self) -> None:
        self._dirty = False
        render(self.figure, self._vars, self._results, self.options(), self._prepared)
        self.canvas.draw_idle()
