"""The Figure tab: options bar + matplotlib canvas. Drawing lives in render.py."""

import json
import threading
import time
from dataclasses import asdict, fields
from typing import Any

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import QSettings, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QToolButton, QVBoxLayout, QWidget,
)

from .. import rasterize
from ..drawing import layers_of

from ..plotspec import Variable
from .flow_layout import FlowLayout, labelled
from ..render import (
    AGG_GRID_MODES, COMPLEX_MODES, FILE_COLOR_MODES, HEAT_DUPLICATE_MODES, HEAT_ROW_MODES, STYLES, PlotOptions,
    RenderCancelled, all_colormaps, render,
)


class _Canvas(FigureCanvasQTAgg):
    """A canvas that can be drawn in a background thread: while `busy`, the window
    keeps showing the previous picture and nothing in the GUI thread touches the
    figure (draw requests and resizes wait until the background drawing is done)."""

    def __init__(self, figure):
        super().__init__(figure)
        self.busy = False
        self._pending_draw = False
        self._pending_resize = False

    def draw(self):
        if self.busy:
            self._pending_draw = True
            return
        super().draw()

    def draw_idle(self, *args, **kwargs):
        if self.busy:
            self._pending_draw = True
            return
        super().draw_idle(*args, **kwargs)

    def resizeEvent(self, event):
        if self.busy:
            self._pending_resize = True
            return
        super().resizeEvent(event)

    def finished_background(self, renderer, key) -> None:
        """Show the picture drawn in the background (renderer of the current size)."""
        self.busy = False
        if renderer is not None and key == (*self.get_width_height(physical=True), self.figure.dpi):
            self.renderer, self._lastKey = renderer, key
            self.update()
        else:
            self._pending_draw = True
        if self._pending_resize:
            self._pending_resize = False
            from PySide6.QtGui import QResizeEvent
            super().resizeEvent(QResizeEvent(self.size(), self.size()))
        if self._pending_draw:
            self._pending_draw = False
            super().draw_idle()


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
        self.layout: dict = {}  # free subplot layout (layout.py); empty: Row/Col
        self.layout_changed = None  # set by the main window: the plot setup shows Subplot / Y axis
        self.variables_provider = None  # the plot setup's (live) variables, for "From Row/Col"

        self.figure = Figure(layout="constrained")
        self.canvas = _Canvas(self.figure)
        self.canvas.setFocusPolicy(Qt.ClickFocus)  # matplotlib keys (p, o, h, ...) after a click
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        # very many lines: images drawn by helper processes (drawing.LinesLayer, rasterize.py)
        self.use_layers = True
        self._layer_timer = QTimer(self, singleShot=True, timeout=self._start_layers)
        self._layer_poll = QTimer(self, timeout=self._poll_layers)
        self.canvas.mpl_connect("draw_event", self._on_draw_event)
        self._layer_box = QWidget(self.canvas)
        box = QHBoxLayout(self._layer_box)
        box.setContentsMargins(8, 4, 4, 4)
        self._layer_note = QLabel()
        stop = QPushButton("Cancel")
        stop.clicked.connect(self._cancel_layers)
        box.addWidget(self._layer_note)
        box.addWidget(stop)
        self._layer_box.setStyleSheet("background: rgba(255, 255, 220, 230); border-radius: 4px;")
        self._layer_box.move(10, 10)
        self._layer_box.hide()
        self._draw_box = QWidget(self.canvas)
        box2 = QHBoxLayout(self._draw_box)
        box2.setContentsMargins(8, 4, 4, 4)
        self._draw_note = QLabel()
        stop2 = QPushButton("Cancel")
        stop2.clicked.connect(self.stop_drawing)
        box2.addWidget(self._draw_note)
        box2.addWidget(stop2)
        self._draw_box.setStyleSheet("background: rgba(255, 255, 220, 230); border-radius: 4px;")
        self._draw_box.move(10, 10)
        self._draw_box.hide()
        self._stop_drawing = False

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
        self.split_share_x = QCheckBox("Panels share x")
        self.split_share_x.setToolTip("Panels for groups of files (Files → Split by, or a block repeated per group\n"
                                      "in Layout…): on: the same x range in all; off: each its own (e.g. spectra\n"
                                      "around different frequencies)")
        self.split_share_y = QCheckBox("Panels share y")
        self.split_share_y.setChecked(True)
        self.split_share_y.setToolTip("Panels for groups of files (Files → Split by, or a block repeated per group\n"
                                      "in Layout…): on: the same y range in all; off: each its own")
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
                        "share_x_all": self.share_x_all, "share_y_all": self.share_y_all,
                        "split_share_y": self.split_share_y, "split_share_x": self.split_share_x}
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
        self.layout_button = QPushButton("Layout…")
        self.layout_button.setToolTip("Free subplot layout: spans, nested grids, per-subplot titles, limits,\n"
                                      "log scales, a second y axis and sharing groups")
        self.layout_button.clicked.connect(self.edit_layout)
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
        for w in (self.toolbar, self.export_button, self.layout_button, self.grid, self.legend, self.logx, self.logy,
                  self.share_x_all, self.share_y_all, self.split_share_x, self.split_share_y, self.style, self.complex_mode,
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
            split_share_y=self.split_share_y.isChecked(),
            split_share_x=self.split_share_x.isChecked(),
            agg_grid=self.agg_grid.currentText(),
            layout=dict(self.layout),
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
        self.layout = dict(saved.get("layout") or {}) if isinstance(saved.get("layout", {}), dict) else {}
        for key, value in saved.items():
            if key not in known or key == "layout":
                continue
            if key in self._checks:
                self._checks[key].setChecked(bool(value))
            elif key in self._combos and self._combos[key].findText(str(value)) >= 0:
                self._combos[key].setCurrentText(str(value))

    def edit_layout(self) -> None:
        from .layout_dialog import LayoutDialog

        def applied(spec):
            self.layout = spec
            if self.layout_changed is not None:
                self.layout_changed()
            self._on_option_changed()

        LayoutDialog(self.layout, self.variables_provider() if self.variables_provider else self._vars,
                     applied, self).exec()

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
        """Build and draw the figure in a background thread; the window keeps showing
        the previous picture meanwhile (quick figures appear at once)."""
        self._dirty = False
        self._cancel_layers()
        self._render_gen = getattr(self, "_render_gen", 0) + 1
        gen = self._render_gen
        canvas = self.canvas
        if canvas.busy:  # still drawing the previous figure: it notices, stops, and then this one starts
            self._queued = True
            return
        args = (self._vars, self._results, self.options(), self._prepared)
        w, h = canvas.get_width_height(physical=True)
        key = (w, h, self.figure.dpi)
        box = {}

        def run():
            from matplotlib.backends.backend_agg import RendererAgg
            try:
                render(self.figure, *args, cancelled=lambda: gen != self._render_gen or self._stop_drawing,
                       layers=self.use_layers)
                renderer = RendererAgg(w, h, key[2])
                self.figure.draw(renderer)
                box["renderer"] = renderer
            except RenderCancelled:
                box["cancelled"] = True
            except Exception as e:  # noqa: BLE001 - drawn into the figure afterwards
                box["error"] = e

        self._stop_drawing = False
        canvas.busy = True
        thread = threading.Thread(target=run, daemon=True, name="npyviewer-draw")
        thread.start()
        thread.join(0.08)  # quick figures: no flicker, no overlay
        started = time.perf_counter()

        def poll():
            if thread.is_alive():
                if time.perf_counter() - started > 0.2 and not self._draw_box.isVisible():
                    self._draw_note.setText("Drawing the figure…")
                    self._draw_box.show()
                    self._draw_box.raise_()
                QTimer.singleShot(30, poll)
                return
            self._draw_box.hide()
            renderer = box.get("renderer")
            if "error" in box or "cancelled" in box:
                self.figure.clear()
                text = ("Drawing cancelled - change an option or the plot setup to draw again."
                        if "cancelled" in box else f"Drawing failed: {box['error']}")
                self.figure.text(0.5, 0.5, text, ha="center", va="center", color="0.4", wrap=True)
                renderer = None
            canvas.finished_background(renderer, key)
            if renderer is not None:
                self._on_draw_event(None)  # images of very many lines for this figure
            if getattr(self, "_queued", False):
                self._queued = False
                self.redraw()
        poll()

    def stop_drawing(self) -> None:
        self._stop_drawing = True

    def wait_drawn(self, timeout: float = 60.0) -> None:
        """Wait until a background drawing is shown (for code that needs the finished figure)."""
        from PySide6.QtWidgets import QApplication
        end = time.perf_counter() + timeout
        while self.canvas.busy and time.perf_counter() < end:
            QApplication.processEvents()
            time.sleep(0.01)

    # ------------------------------------------- lines drawn by helper processes
    def _on_draw_event(self, _event) -> None:
        """After every draw: do the images of very many lines (drawing.LinesLayer) still
        fit the axes' size and view? If not, ask for new ones (after a short pause, so
        zooming with the mouse wheel does not start a new image for every step)."""
        if threading.current_thread() is not threading.main_thread() or self.canvas.busy:
            return  # the background drawing: checked when it is shown
        stale = [layer for layer in layers_of(self.figure)
                 if layer.wanted() not in (layer.target, layer.pending_target)]
        if stale:
            self._layer_timer.start(120)

    def _start_layers(self) -> None:
        started = 0
        for layer in layers_of(self.figure):
            wanted = layer.wanted()
            if wanted not in (layer.target, layer.pending_target):
                try:
                    layer.start(wanted)
                    started += layer.count
                except Exception:  # noqa: BLE001 - helper processes unavailable: draw directly
                    layer.failed = True
                    layer._draw_directly()
                    self.canvas.draw_idle()
        if started:
            self._layer_note.setText(f"Drawing {started} lines on {rasterize.workers()} cores…")
            self._layer_box.show()
            self._layer_box.raise_()
            self._layer_poll.start(40)

    def _poll_layers(self) -> None:
        changed, pending = False, False
        for layer in layers_of(self.figure):
            changed |= layer.poll()
            pending |= layer.request is not None
        if changed:
            self.canvas.draw_idle()
        if not pending:
            self._layer_poll.stop()
            self._layer_box.hide()

    def _cancel_layers(self) -> None:
        for layer in layers_of(self.figure):
            layer.cancel()
        self._layer_poll.stop()
        self._layer_timer.stop()
        self._layer_box.hide()

    def wait_layers(self, timeout: float = 30.0) -> None:
        """Wait until the images of very many lines are drawn (for tests and exports)."""
        import time
        self._start_layers()
        end = time.perf_counter() + timeout
        while any(layer.request is not None for layer in layers_of(self.figure)) and time.perf_counter() < end:
            self._poll_layers()
            time.sleep(0.02)
        self._poll_layers()
