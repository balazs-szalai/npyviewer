"""Right-hand panel: Info / Table / Plot tabs for the selected item."""

from typing import Any

from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import QPlainTextEdit, QTabWidget

from ..introspect import as_array, is_plottable, summary_text
from .array_table import ArrayTable
from .figure_view import FigureView
from .plot_view import PlotView

INFO, TABLE, PLOT, FIGURE = range(4)


class DetailPanel(QTabWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.precision = 6

        self.info = QPlainTextEdit()
        self.info.setReadOnly(True)
        self.info.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.info.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))

        self.table = ArrayTable()
        self.plot = PlotView()
        self._plot_dirty = False
        self._plot_data = None

        self.addTab(self.info, "Info")
        self.addTab(self.table, "Table")
        self.figure = FigureView()
        self.addTab(self.plot, "Quick plot")
        self.addTab(self.figure, "Figure")
        self.setTabToolTip(PLOT, "Plot of the item selected in the tree, against its index")
        self.setTabToolTip(FIGURE, "Your custom figure, built in the Plot setup panel")

        self.table.sliceChanged.connect(self._on_slice)
        self.currentChanged.connect(self._on_tab_changed)

    def set_precision(self, p: int) -> None:
        self.precision = p
        self.table.set_precision(p)

    def show_object(self, obj: Any, path: str = "") -> None:
        header = f"{path}\n{'─' * max(20, len(path))}\n" if path else ""
        self.info.setPlainText(header + summary_text(obj, self.precision))

        arr = as_array(obj)
        self.setTabEnabled(TABLE, arr is not None)
        self.table.set_array(arr)  # emits sliceChanged → plot data
        self.setTabEnabled(PLOT, is_plottable(arr))
        if not self.isTabEnabled(self.currentIndex()):
            self.setCurrentIndex(INFO)

    def show_message(self, text: str) -> None:
        self.info.setPlainText(text)
        self.table.set_array(None)
        self.setTabEnabled(TABLE, False)
        self.setTabEnabled(PLOT, False)
        self.setCurrentIndex(INFO)

    # Plotting can be slow, so only draw when the Plot tab is actually visible.
    def _on_slice(self, arr) -> None:
        self._plot_data = arr
        self._plot_dirty = True
        if self.currentIndex() == PLOT:
            self._draw_plot()

    def _on_tab_changed(self, index: int) -> None:
        if index == PLOT and self._plot_dirty:
            self._draw_plot()

    def _draw_plot(self) -> None:
        self._plot_dirty = False
        self.plot.set_array(self._plot_data)
