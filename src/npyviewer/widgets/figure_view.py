"""The Figure tab: options bar + matplotlib canvas. Drawing lives in render.py."""

import json
import threading
import time
from dataclasses import asdict, fields
from typing import Any

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import QSettings, Qt, QTimer, Signal
import numpy as np
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QHBoxLayout, QLabel, QMenu, QPushButton, QScrollArea, QSizePolicy,
    QToolButton, QVBoxLayout, QWidget,
)

from .. import rasterize, textfit
from ..drawing import layers_of

from ..plotspec import Variable
from .flow_layout import FlowLayout, labelled
from .theme import error_color, is_dark, note_box_style
from ..render import (
    COMPLEX_MODES, FILE_COLOR_MODES, HEAT_DUPLICATE_MODES, HEAT_ROW_MODES, PAGES, SPACINGS, STYLES, TEXT_SIZES,
    AUTO_PAGE, PlotOptions, RenderCancelled, all_colormaps, page_size_cm, render,
)


# ---------------------------------------------------------------- the layout, once
def freeze_layout(fig) -> None:
    """Keep the subplots where matplotlib's constrained layout put them; later redraws
    (zoom, pan, new images) then skip the layout - with many subplots it is often the
    slowest part of drawing. unfreeze_layout() before the figure's size changes."""
    from matplotlib.layout_engine import ConstrainedLayoutEngine
    engine = fig.get_layout_engine()
    if isinstance(engine, ConstrainedLayoutEngine):
        params = engine.get()
        fig._npyviewer_layout = {k: params[k] for k in ("w_pad", "h_pad", "wspace", "hspace") if k in params}
        fig._npyviewer_layout_inches = tuple(round(float(v), 4) for v in fig.get_size_inches())
        fig._npyviewer_layout_view = _view(fig)
        fig.set_layout_engine("none")


def unfreeze_layout(fig) -> None:
    params = getattr(fig, "_npyviewer_layout", None)
    if params is not None:
        fig._npyviewer_layout = None
        fig.set_layout_engine("constrained", **params)


def layout_is_stale(fig) -> bool:
    """The figure's size (in inches) changed since the layout was kept."""
    if getattr(fig, "_npyviewer_layout", None) is None:
        return False
    return tuple(round(float(v), 4) for v in fig.get_size_inches()) != fig._npyviewer_layout_inches


def view_changed_since_layout(fig) -> bool:
    return getattr(fig, "_npyviewer_layout", None) is not None and _view(fig) != fig._npyviewer_layout_view


def _view(fig):
    return tuple((tuple(round(v, 12) for v in ax.get_xlim()), tuple(round(v, 12) for v in ax.get_ylim()))
                 for ax in fig.axes)


def _hide_data(fig) -> list:
    """Make the data artists invisible (for drawing only to measure the texts); returns them."""
    from .. import textfit as _tf
    hidden = []
    for ax in _tf.all_axes(fig):
        for a in (*ax.images, *ax.collections, *ax.lines):
            if a.get_visible():
                a.set_visible(False)
                hidden.append(a)
    return hidden


class _Canvas(FigureCanvasQTAgg):
    """A canvas that can be drawn in a background thread: while `busy`, the window
    keeps showing the previous picture and nothing in the GUI thread touches the
    figure (draw requests and resizes wait until the background drawing is done)."""

    def __init__(self, figure):
        super().__init__(figure)
        self.busy = False
        self._pending_draw = False
        self._pending_resize = False
        self.outlines: list = []  # Bboxes (display pixels) of overlapping texts, drawn on top in red

    def wheelEvent(self, event):
        if event.modifiers() & Qt.ControlModifier and getattr(self, "zoom_request", None) is not None:
            steps = event.angleDelta().y() / 120.0
            if steps:
                self.zoom_request(1.25 ** steps, event.position().toPoint())
            event.accept()
            return
        super().wheelEvent(event)  # matplotlib's scroll event ...
        event.ignore()              # ... and the scroll area scrolls

    def _keep_preview(self) -> None:
        """The current picture, to show stretched while the figure is drawn at a new size
        (zooming the view, resizing): instant feedback instead of a blank canvas."""
        renderer = getattr(self, "renderer", None)
        if renderer is None or getattr(self, "last_draw_seconds", 0) <= self.SLOW_DRAW:
            return
        try:
            buf = np.asarray(renderer.buffer_rgba())
            h, w = buf.shape[:2]
            self._preview = QImage(buf.data, w, h, 4 * w, QImage.Format_RGBA8888).copy()
        except Exception:  # noqa: BLE001
            self._preview = None

    def _size_is_stale(self) -> bool:
        renderer = getattr(self, "renderer", None)
        if renderer is None:
            return True
        w, h = self.get_width_height(physical=True)
        return (int(renderer.width), int(renderer.height)) != (w, h)

    def paintEvent(self, event):
        preview = getattr(self, "_preview", None)
        if preview is not None:
            if self.busy or self._size_is_stale():
                painter = QPainter(self)
                painter.setRenderHint(QPainter.SmoothPixmapTransform)
                painter.drawImage(self.rect(), preview)
                painter.end()
                return
            self._preview = None
        super().paintEvent(event)
        if not self.outlines or self.busy:
            return
        ratio = self.device_pixel_ratio or 1.0
        height = self.figure.bbox.height
        # (boxes found at another zoom: the layout is kept, so everything just scales)
        k = self.figure.dpi / (getattr(self, "outlines_dpi", None) or self.figure.dpi)
        painter = QPainter(self)
        painter.setPen(QPen(QColor(220, 30, 30), 1.6))
        painter.setBrush(QColor(255, 60, 60, 40))
        for b in self.outlines:
            painter.drawRect(int(k * b.x0 / ratio) - 1, int((height - k * b.y1) / ratio) - 1,
                             int(k * b.width / ratio) + 2, int(k * b.height / ratio) + 2)
        painter.end()

    def print_figure(self, *args, **kwargs):
        """Saving (the toolbar's save button): images of heatmaps / very many lines drawn
        again by the helper processes at the saved file's resolution, not the screen's."""
        layers = layers_of(self.figure)
        if not layers:
            return super().print_figure(*args, **kwargs)
        import matplotlib as mpl
        dpi = kwargs.get("dpi") or mpl.rcParams["savefig.dpi"]
        if not isinstance(dpi, (int, float)):
            dpi = getattr(self.figure, "_original_dpi", self.figure.dpi)
        k = max(float(dpi) / self.figure.dpi, 0.1)
        kept = []
        try:
            for layer in layers:
                kept.append((layer, layer.image.get_array(), layer.image.get_extent(), layer.target))
                w, h, ldpi, xlim, ylim = layer.wanted()
                layer.start((max(1, int(round(w * k))), max(1, int(round(h * k))), ldpi * k, xlim, ylim))
            end = time.perf_counter() + 300
            while time.perf_counter() < end and any(
                    layer.request is not None and not layer.request.done() for layer in layers):
                time.sleep(0.02)
            for layer in layers:
                layer.poll()
            return super().print_figure(*args, **kwargs)
        finally:
            for layer, data, extent, target in kept:
                if getattr(layer, "image", None) is None or layer.image.axes is None:
                    continue  # (drawn directly instead)
                layer.cancel()
                if data is not None:
                    layer.image.set_data(data)
                    layer.image._extent = tuple(extent)
                layer.target = target

    SLOW_DRAW = 0.12  # seconds: slower redraws (zoom, pan, new line images) go to a background thread

    def draw(self):
        if self.busy:
            self._pending_draw = True
            return
        if getattr(self, "background_draw", None) is not None and getattr(self, "last_draw_seconds", 0) > self.SLOW_DRAW:
            self.background_draw()  # the window stays responsive meanwhile
            return
        if layout_is_stale(self.figure):
            unfreeze_layout(self.figure)
        t = time.perf_counter()
        super().draw()
        self.last_draw_seconds = time.perf_counter() - t
        freeze_layout(self.figure)

    def draw_idle(self, *args, **kwargs):
        if self.busy:
            self._pending_draw = True
            return
        super().draw_idle(*args, **kwargs)

    def resizeEvent(self, event):
        if getattr(self, "_preview", None) is None:
            self._keep_preview()
        if self.busy:
            self._pending_resize = True
            return
        super().resizeEvent(event)

    def draw_event_after_background(self) -> None:
        """matplotlib's draw_event (blitting tools, line image checks) for a background drawing."""
        from matplotlib.backend_bases import DrawEvent
        try:
            DrawEvent("draw_event", self, self.renderer)._process()
        except Exception:  # noqa: BLE001
            pass

    def finished_background(self, renderer, key) -> None:
        """Show the picture drawn in the background (renderer of the current size)."""
        self.busy = False
        page = getattr(self, "_pending_page", None)
        if page is not None:  # the page size changed meanwhile
            self._pending_page = None
            self.figure.set_dpi(page[0] * (self.device_pixel_ratio or 1.0))
            self.figure.set_size_inches(page[1], page[2], forward=False)
            self._pending_draw = True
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


def fit_geometry(avail_w: int, avail_h: int, inches, zoom: float, window_mode: bool, margin: int = 12):
    """(pixels per inch, canvas width, canvas height) for a figure of `inches` shown in a
    viewport of avail_w x avail_h (logical pixels) at `zoom` (1 = fit)."""
    wi, hi = inches
    if window_mode:
        scale = 100.0
    else:
        scale = max(10.0, min((avail_w - 2 * margin) / wi, (avail_h - 2 * margin) / hi))
    scale *= zoom
    return scale, max(int(round(wi * scale)), 10), max(int(round(hi * scale)), 10)


class _PageHolder(QWidget):
    """The content of the figure's scroll area: holds the canvas.

    Size "Window": the figure is as large as the viewport (at zoom 100 %). A page size
    (cm) or a grown figure (Size "Auto"): that size in inches, scaled to fit, so texts and
    spacing look as they will in the saved image. Zoom (Ctrl+wheel, the - / + buttons)
    shows it larger or smaller - the figure keeps its size in inches, only the screen
    pixels per inch change; the scroll bars move around in it. matplotlib's own zoom and
    pan (inside the plots) are not affected."""

    def __init__(self, canvas, scroll, parent=None):
        super().__init__(parent)
        self.canvas = canvas
        self.scroll = scroll
        canvas.setParent(self)
        self.page_cm = None
        self.auto_inches = None   # Size "Auto": the size the drawing grew to
        self.zoom = 1.0
        self.setStyleSheet("background: #3a3a3a;" if is_dark() else "background: #d8d8d8;")

    def set_page(self, page_cm) -> None:
        if page_cm != self.page_cm:
            self.page_cm = page_cm
            self.place()

    def window_inches(self):
        vp = self.scroll.viewport()
        return (max(vp.width(), 50) / 100.0, max(vp.height(), 50) / 100.0)

    def inches(self):
        if self.page_cm is not None:
            return (self.page_cm[0] / 2.54, self.page_cm[1] / 2.54)
        if self.auto_inches is not None:
            return tuple(self.auto_inches)
        return self.window_inches()

    def place(self) -> None:
        fig, canvas = self.canvas.figure, self.canvas
        vp = self.scroll.viewport()
        aw, ah = max(vp.width(), 50), max(vp.height(), 50)
        window_mode = self.page_cm is None and self.auto_inches is None
        inches = self.inches()
        scale, cw, ch = fit_geometry(aw, ah, inches, self.zoom, window_mode)
        margin = 0 if window_mode and self.zoom == 1.0 else 12
        self.resize(max(aw, cw + 2 * margin), max(ah, ch + 2 * margin))
        fig._original_dpi = scale
        ratio = canvas.device_pixel_ratio or 1.0
        if not canvas.busy:  # (a background drawing picks the new size up when it is done)
            fig.set_dpi(scale * ratio)
            fig.set_size_inches(*inches, forward=False)
        else:
            canvas._pending_page = (scale, *inches)
        x = margin if cw + 2 * margin > aw else (self.width() - cw) // 2
        y = margin if ch + 2 * margin > ah else (self.height() - ch) // 2
        canvas.setGeometry(x, y, cw, ch)


class _Scroll(QScrollArea):
    """The figure's scroll area: Ctrl+wheel zooms (the canvas sends those up)."""

    def __init__(self, view):
        super().__init__()
        self.view = view
        self.setWidgetResizable(False)
        self.setAlignment(Qt.AlignCenter)
        self.setFrameShape(QScrollArea.NoFrame)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.widget() is not None:
            self.widget().place()


class FigureView(QWidget):
    exportRequested = Signal()
    exportApiRequested = Signal()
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
        self._layer_box.setStyleSheet(note_box_style())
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
        self._draw_box.setStyleSheet(note_box_style())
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
                                      "in Layout…): on: the same y range in all; off: each its own.\n"
                                      "(Not for heatmaps: their y is a position, e.g. each group's own temperatures.)")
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

        self.page = QComboBox()
        self.page.addItems(PAGES)
        self.page.setToolTip("The figure's size. Window: as large as the window. A page size: the window shows\n"
                             "exactly that page (scaled to fit) - texts, ticks and spacing as in the saved image\n"
                             "and the exported script.")
        self.page_w = QDoubleSpinBox()
        self.page_h = QDoubleSpinBox()
        for spin, value in ((self.page_w, 16.0), (self.page_h, 10.0)):
            spin.setRange(2.0, 200.0)
            spin.setDecimals(1)
            spin.setSingleStep(0.5)
            spin.setSuffix(" cm")
            spin.setValue(value)
            spin.setKeyboardTracking(False)
        self.page_w.setToolTip("Custom width")
        self.page_h.setToolTip("Custom height")
        self.text_size = QComboBox()
        self.text_size.addItems(TEXT_SIZES)
        self.text_size.setToolTip("Base text size in pt (tick labels, labels; titles and legends scale with it)")
        self.spacing = QComboBox()
        self.spacing.addItems(SPACINGS)
        self.spacing.setCurrentText("Normal")
        self.spacing.setToolTip("Room between the subplots (and around them)")
        self.avoid_overlaps = QCheckBox("Avoid overlaps", checked=True)
        self.avoid_overlaps.setToolTip(
            "While drawing: tick labels that crowd each other get a shorter number format\n"
            "(\u00d710^n) and fewer ticks (rotated if still too wide); if texts of different subplots\n"
            "still collide, the text is made a little smaller. Subplots with their own tick\n"
            "settings (Layout\u2026 \u2192 X ticks / Y ticks / X rot) are left alone.")
        self.overlap_button = QToolButton()
        self.overlap_button.setPopupMode(QToolButton.InstantPopup)
        self.overlap_button.setAutoRaise(True)
        self.overlap_menu = QMenu(self.overlap_button)
        self.overlap_button.setMenu(self.overlap_menu)
        self.show_outlines = True
        self.overlaps: list = []
        self.fixes: list = []
        self._overlap_timer = QTimer(self, singleShot=True, interval=250, timeout=self._check_overlaps)
        zoom_box = QWidget()
        zl = QHBoxLayout(zoom_box)
        zl.setContentsMargins(0, 0, 0, 0)
        zl.setSpacing(2)
        self.zoom_label = QToolButton()
        self.zoom_label.setAutoRaise(True)
        self.zoom_label.setToolTip("Zoom of the view (Ctrl + mouse wheel); click: fit (100 %).\n"
                                   "The figure keeps its size - this only looks closer. matplotlib's own zoom /\n"
                                   "pan (toolbar) still move the data inside the plots.")
        self.zoom_label.clicked.connect(lambda: self.set_zoom(1.0))
        for text, factor, tip in (("\u2212", 1 / 1.25, "Zoom out (Ctrl + wheel)"), ("+", 1.25, "Zoom in (Ctrl + wheel)")):
            b = QToolButton()
            b.setText(text)
            b.setAutoRaise(True)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, f=factor: self.zoom_by(f))
            zl.addWidget(b)
            if text != "+":
                zl.addWidget(self.zoom_label)
        self.zoom_box = zoom_box
        self._set_overlap_status()

        self._checks = {"grid": self.grid, "legend": self.legend, "logx": self.logx,
                        "logy": self.logy, "cmap_reverse": self.cmap_reverse,
                        "robust": self.robust, "log_color": self.log_color,
                        "share_x_all": self.share_x_all, "share_y_all": self.share_y_all,
                        "split_share_y": self.split_share_y, "split_share_x": self.split_share_x,
                        "avoid_overlaps": self.avoid_overlaps}
        self._combos = {"style": self.style, "complex_mode": self.complex_mode, "cmap": self.cmap,
                        "file_colors": self.file_colors, "heat_rows": self.heat_rows,
                        "heat_duplicates": self.heat_duplicates, "page": self.page,
                        "text_size": self.text_size, "spacing": self.spacing}
        self._spins = {"page_w": self.page_w, "page_h": self.page_h}
        self._restore_options()
        for w in self._checks.values():
            w.toggled.connect(self._on_option_changed)
        for w in self._combos.values():
            w.currentIndexChanged.connect(self._on_option_changed)
        for w in self._spins.values():
            w.valueChanged.connect(self._on_option_changed)
        self._update_page_widgets()

        self.export_button = QPushButton("Export script")
        self.export_button.setToolTip(
            "Save the figure as a Python script:\n"
            "- standalone: loads the files and draws with plain matplotlib (no NPY Viewer needed)\n"
            "- NPY Viewer script: uses npyviewer - folders stay folders, parallel loading and\n"
            "  computing, results as NumPy - to extend with your own code")
        export_menu = QMenu(self.export_button)
        export_menu.addAction("Standalone script (plain matplotlib)…", self.exportRequested.emit)
        export_menu.addAction("NPY Viewer script (uses npyviewer)…", self.exportApiRequested.emit)
        self.export_button.setMenu(export_menu)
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
                  labelled("File colours:", self.file_colors),
                  labelled("Size:", self.page), self.page_w, self.page_h, labelled("Text:", self.text_size),
                  labelled("Spacing:", self.spacing), self.avoid_overlaps, self.overlap_button,
                  labelled("View:", self.zoom_box),
                  help_button):
            flow.addWidget(w)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(options)
        self.scroll = _Scroll(self)
        self.holder = _PageHolder(self.canvas, self.scroll)
        self.scroll.setWidget(self.holder)
        self.canvas.zoom_request = self.zoom_by
        self.canvas.background_draw = self._background_draw
        layout.addWidget(self.scroll, 1)
        self.holder.set_page(page_size_cm(self.options()))
        self._show_zoom()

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
            page=self.page.currentText(),
            page_w=self.page_w.value(),
            page_h=self.page_h.value(),
            text_size=float(self.text_size.currentText()) if self.text_size.currentText() != "auto" else 0.0,
            spacing=self.spacing.currentText(),
            avoid_overlaps=self.avoid_overlaps.isChecked(),
            layout=dict(self.layout),
        )

    # The options are remembered between sessions.
    def _update_page_widgets(self) -> None:
        custom = self.page.currentText() == "Custom"
        self.page_w.setVisible(custom)
        self.page_h.setVisible(custom)
        if hasattr(self, "holder"):
            if self.page.currentText() != AUTO_PAGE:
                self.holder.auto_inches = None
            self.holder.set_page(page_size_cm(self.options()))

    def _on_option_changed(self, *_):
        self._update_page_widgets()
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
            elif key == "text_size":
                text = "auto" if not value else (str(int(value)) if float(value).is_integer() else str(value))
                if self.text_size.findText(text) >= 0:
                    self.text_size.setCurrentText(text)
            elif key in self._combos and self._combos[key].findText(str(value)) >= 0:
                self._combos[key].setCurrentText(str(value))
            elif key in getattr(self, "_spins", {}):
                try:
                    self._spins[key].setValue(float(value))
                except (TypeError, ValueError):
                    pass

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
        widgets = list(self._checks.values()) + list(self._combos.values()) + list(self._spins.values())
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
        opts = self.options()
        args = (self._vars, self._results, opts, self._prepared)
        unfreeze_layout(self.figure)
        auto = opts.page == AUTO_PAGE
        if auto and self.holder.auto_inches is not None:  # start again from the window's size
            self.holder.auto_inches = None
            self.holder.place()
        w, h = canvas.get_width_height(physical=True)
        key = (w, h, self.figure.dpi)
        start_inches = tuple(self.figure.get_size_inches())
        box = {}

        def run():
            from matplotlib.backends.backend_agg import RendererAgg
            try:
                render(self.figure, *args, cancelled=lambda: gen != self._render_gen or self._stop_drawing,
                       layers=self.use_layers)

                def draw(_previous, light=True):
                    """light: without the data (images, lines, meshes) - only the texts' places
                    matter for finding overlaps, and drawing the data is the slow part."""
                    fig = self.figure
                    hidden = _hide_data(fig) if light else []
                    try:
                        r = RendererAgg(int(round(fig.bbox.width)), int(round(fig.bbox.height)), fig.dpi)
                        t = time.perf_counter()
                        fig.draw(r)
                        if not light:
                            canvas.last_draw_seconds = time.perf_counter() - t
                    finally:
                        for a in hidden:
                            a.set_visible(True)
                    return r

                def grow():
                    wi, hi = self.figure.get_size_inches()
                    if max(wi, hi) > 4 * max(start_inches) or max(wi, hi) * self.figure.dpi > 9000:
                        return False
                    self.figure.set_size_inches(wi * 1.2, hi * 1.2, forward=False)
                    return True
                if opts.avoid_overlaps and self._results:
                    box["fixes"], box["overlaps"], renderer = textfit.fix(self.figure, draw,
                                                                          grow=grow if auto else None)
                    grown = tuple(self.figure.get_size_inches())
                    if auto and (grown[0] > start_inches[0] + 1e-6 or grown[1] > start_inches[1] + 1e-6):
                        box["grown"] = grown
                else:
                    renderer = draw(None)
                    box["overlaps"], box["fixes"] = textfit.find_overlaps(self.figure, renderer), []
                # the layout is done: keep it (redraws after zooming / panning skip matplotlib's
                # layout, often the slowest part with many subplots) and draw with the data
                freeze_layout(self.figure)
                if "grown" not in box:
                    renderer = draw(None, light=False)
                    try:  # (where the texts really are now, for the overlap count and outlines)
                        box["overlaps"] = textfit.find_overlaps(self.figure, renderer)
                    except Exception:  # noqa: BLE001
                        pass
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
            self.overlaps, self.fixes = box.get("overlaps", []), box.get("fixes", [])
            self._set_overlap_status()
            shown_key = key
            if "grown" in box:  # Size "Auto": the figure grew - show it at its new size (scaled to fit)
                canvas.busy = False
                self.holder.auto_inches = box["grown"]
                self.holder.place()
                canvas.busy = True
                shown_key = None
                renderer = None  # drawn at the new size by the GUI
            canvas.finished_background(renderer, shown_key)
            if renderer is not None:
                self._on_draw_event(None)  # images of very many lines for this figure
            if getattr(self, "_queued", False):
                self._queued = False
                self.redraw()
        poll()

    # ------------------------------------------------ zooming the view
    MAX_PIXELS = 7000  # the canvas is at most this many logical pixels wide / high

    def zoom_by(self, factor: float, anchor=None) -> None:
        self.set_zoom(self.holder.zoom * factor, anchor)

    def set_zoom(self, zoom: float, anchor=None) -> None:
        """anchor: a point in the canvas (logical pixels) to keep under the mouse."""
        inches = self.holder.inches()
        window_mode = self.holder.page_cm is None and self.holder.auto_inches is None
        vp = self.scroll.viewport()
        base, _, _ = fit_geometry(max(vp.width(), 50), max(vp.height(), 50), inches, 1.0, window_mode)
        largest = self.MAX_PIXELS / max(inches[0] * base, inches[1] * base, 1.0)
        zoom = float(min(max(zoom, 0.25), max(1.0, largest)))
        if abs(zoom - 1.0) < 0.03:
            zoom = 1.0
        old = self.holder.zoom
        if zoom == old:
            return
        hbar, vbar = self.scroll.horizontalScrollBar(), self.scroll.verticalScrollBar()
        if anchor is not None:
            ax_, ay_ = anchor.x() + self.canvas.x(), anchor.y() + self.canvas.y()
            vx, vy = ax_ - hbar.value(), ay_ - vbar.value()
        self.holder.zoom = zoom
        self.holder.place()
        if anchor is not None:
            k = zoom / old
            hbar.setValue(int((anchor.x() * k) + self.canvas.x() - vx))
            vbar.setValue(int((anchor.y() * k) + self.canvas.y() - vy))
        self._show_zoom()

    def _show_zoom(self) -> None:
        self.zoom_label.setText(f"{self.holder.zoom * 100:.0f} %")

    # ------------------------------------------------ overlapping texts
    def _check_overlaps(self) -> None:
        if self.canvas.busy:
            self._overlap_timer.start()  # (after that drawing)
            return
        renderer = getattr(self.canvas, "renderer", None)
        if renderer is not None and renderer is getattr(self, "_overlaps_renderer", None):
            return  # (already found by the background drawing of this picture)
        try:
            renderer = self.canvas.get_renderer()
            overlaps = textfit.find_overlaps(self.figure, renderer)
        except Exception:  # noqa: BLE001 - nothing to report then
            overlaps = []
        self._apply_overlaps(overlaps)

    def _apply_overlaps(self, overlaps) -> None:
        view = _view(self.figure)
        known = {o.text for o in self.overlaps}
        new = [o for o in overlaps if o.text not in known and o.kind != "squeezed"]
        if new and view_changed_since_layout(self.figure) and view != getattr(self, "_relaid_view", None):
            self._relaid_view = view
            unfreeze_layout(self.figure)  # zoomed / panned: new tick labels collide - lay out once more
            self.canvas.draw_idle()
            self._overlap_timer.start()
            return
        self.overlaps = overlaps
        self._set_overlap_status()
        self.canvas.update()

    def _set_overlap_status(self) -> None:
        n = len(self.overlaps)
        b = self.overlap_button
        b.setText("\u2713 texts clear" if not n else f"\u26a0 {n} overlap{'s' * (n != 1)}")
        b.setStyleSheet("" if not n else f"color: {error_color()}; font-weight: bold;")
        tip = ["Texts that collide in the figure (tick labels, labels, titles, legends, colour bars)."]
        if self.fixes:
            tip.append("Fixed while drawing (Avoid overlaps): " + "; ".join(self.fixes) + ".")
        if n:
            tip.append("Left: " + "; ".join(o.text for o in self.overlaps[:8]) + ("; \u2026" if n > 8 else ""))
            tip.append("Try: a larger Size, a smaller Text size, more Spacing, or per subplot in Layout\u2026: "
                       "X ticks / Y ticks / X rot.")
        b.setToolTip("\n".join(tip))
        menu = self.overlap_menu
        menu.clear()
        act = menu.addAction("Outline overlapping texts in red")
        act.setCheckable(True)
        act.setChecked(self.show_outlines)
        act.toggled.connect(self._toggle_outlines)
        if self.fixes:
            menu.addSection("Fixed while drawing")
            for f in self.fixes[:12]:
                menu.addAction(f).setEnabled(False)
        if n:
            menu.addSection("Overlaps")
            for o in self.overlaps[:20]:
                menu.addAction(o.text).setEnabled(False)
        self.canvas.outlines = [bb for o in self.overlaps for bb in o.boxes] if self.show_outlines else []
        self.canvas.outlines_dpi = self.figure.dpi

    def _toggle_outlines(self, on: bool) -> None:
        self.show_outlines = on
        self._set_overlap_status()
        self.canvas.update()

    def _background_draw(self) -> None:
        """Draw the (unchanged) figure again in a background thread - for redraws after
        zooming, panning or new line images when drawing takes a while."""
        canvas = self.canvas
        if canvas.busy:
            canvas._pending_draw = True
            return
        w, h = canvas.get_width_height(physical=True)
        key = (w, h, self.figure.dpi)
        box = {}

        relayout = layout_is_stale(self.figure)

        def run():
            from matplotlib.backends.backend_agg import RendererAgg
            try:
                if relayout:
                    unfreeze_layout(self.figure)
                r = RendererAgg(w, h, key[2])
                t = time.perf_counter()
                self.figure.draw(r)
                canvas.last_draw_seconds = time.perf_counter() - t
                freeze_layout(self.figure)
                box["renderer"] = r
                try:  # (here, not in the window's thread: with many subplots it takes a moment)
                    box["overlaps"] = textfit.find_overlaps(self.figure, r)
                except Exception:  # noqa: BLE001
                    pass
            except Exception as e:  # noqa: BLE001 - drawn normally afterwards
                box["error"] = e

        canvas.busy = True
        thread = threading.Thread(target=run, daemon=True, name="npyviewer-redraw")
        thread.start()

        def poll():
            if thread.is_alive():
                QTimer.singleShot(15, poll)
                return
            renderer = box.get("renderer")
            if renderer is None:
                canvas.last_draw_seconds = 0.0  # draw it in the GUI thread instead
            canvas.finished_background(renderer, key)
            if renderer is not None and canvas.renderer is renderer and "overlaps" in box:
                self._overlaps_renderer = renderer
                self._apply_overlaps(box["overlaps"])
            if renderer is not None:
                canvas.draw_event_after_background()
        QTimer.singleShot(15, poll)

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
        if _event is not None:
            self._overlap_timer.start()  # zoomed / resized: are texts still clear?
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
            kinds = {getattr(layer, "what", "lines") for layer in layers_of(self.figure) if layer.request is not None}
            what = " and ".join(sorted(kinds)) or "lines"
            self._layer_note.setText(f"Drawing {what} on {rasterize.workers()} cores…")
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
