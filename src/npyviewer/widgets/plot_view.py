"""Embedded matplotlib plot for 1-D and 2-D numeric arrays."""

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from ..introspect import is_plottable

MODES = ["Auto", "Lines", "Image"]


class PlotView(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._arr: np.ndarray | None = None

        self.figure = Figure(layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setFocusPolicy(Qt.ClickFocus)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)

        self.mode = QComboBox()
        self.mode.addItems(MODES)
        self.mode.setToolTip("Auto: 1-D → line, 2-D with a short axis (≤ 8) → lines, else image")
        self.mode.currentIndexChanged.connect(self.redraw)

        top = QHBoxLayout()
        top.addWidget(self.toolbar)
        top.addStretch()
        top.addWidget(QLabel("Mode:"))
        top.addWidget(self.mode)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(top)
        layout.addWidget(self.canvas)

    def set_array(self, arr: np.ndarray | None) -> None:
        self._arr = arr
        self.redraw()

    def redraw(self) -> None:
        fig = self.figure
        fig.clear()
        arr = self._arr
        if not is_plottable(arr) or arr.ndim > 2:
            fig.text(0.5, 0.5, "Nothing to plot for this item", ha="center", va="center")
            self.canvas.draw_idle()
            return

        ax = fig.add_subplot()
        if arr.dtype.kind == "b":
            arr = arr.astype(np.uint8)
        mode = self.mode.currentText()
        if mode == "Auto":
            mode = "Lines" if arr.ndim == 1 or min(arr.shape) <= 8 else "Image"

        if mode == "Image" and arr.ndim == 2:
            data = np.abs(arr) if arr.dtype.kind == "c" else arr
            im = ax.imshow(data, aspect="auto", interpolation="nearest")
            fig.colorbar(im, ax=ax, label="|z|" if arr.dtype.kind == "c" else None)
            ax.set_xlabel("column")
            ax.set_ylabel("row")
        else:
            data = arr if arr.ndim == 1 else arr
            if data.ndim == 2 and data.shape[0] < data.shape[1]:
                data = data.T  # plot along the long axis
            if data.ndim == 1:
                data = data[:, None]
            n_lines = data.shape[1]
            for j in range(n_lines):
                col = data[:, j]
                label = f"{j}" if n_lines > 1 else None
                if col.dtype.kind == "c":
                    ax.plot(col.real, label=f"Re {label or ''}".strip())
                    ax.plot(col.imag, "--", label=f"Im {label or ''}".strip())
                else:
                    ax.plot(col, label=label)
            ax.set_xlabel("index")
            if n_lines > 1 or data.dtype.kind == "c":
                ax.legend(fontsize="small")
            ax.grid(True, alpha=0.3)
        self.canvas.draw_idle()
