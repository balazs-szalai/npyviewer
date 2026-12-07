"""Spreadsheet-like view of 0-D/1-D/2-D arrays, with slice pickers for N-D."""

import numpy as np
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt, Signal
from PySide6.QtWidgets import (
    QHBoxLayout, QLabel, QSpinBox, QTableView, QVBoxLayout, QWidget,
)


class ArrayTableModel(QAbstractTableModel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._arr = np.zeros((0, 0))
        self._fields: tuple[str, ...] | None = None
        self.precision = 6

    def set_array(self, arr: np.ndarray | None) -> None:
        self.beginResetModel()
        self._fields = None
        if arr is None:
            arr = np.zeros((0, 0))
        elif arr.dtype.names and arr.ndim == 1:
            self._fields = arr.dtype.names
        elif arr.ndim == 0:
            arr = arr.reshape(1, 1)
        elif arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        self._arr = arr
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else self._arr.shape[0]

    def columnCount(self, parent=QModelIndex()):
        if parent.isValid():
            return 0
        return len(self._fields) if self._fields else self._arr.shape[1]

    def _fmt(self, v) -> str:
        p = self.precision
        if isinstance(v, (float, np.floating)):
            return f"{v:.{p}g}"
        if isinstance(v, (complex, np.complexfloating)):
            return f"{v.real:.{p}g}{v.imag:+.{p}g}j"
        return str(v)

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        if role == Qt.DisplayRole:
            if self._fields:
                v = self._arr[index.row()][self._fields[index.column()]]
            else:
                v = self._arr[index.row(), index.column()]
            return self._fmt(v)
        if role == Qt.TextAlignmentRole:
            return int(Qt.AlignRight | Qt.AlignVCenter)
        return None

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role != Qt.DisplayRole:
            return None
        if orientation == Qt.Horizontal and self._fields:
            return self._fields[section]
        return str(section)


class ArrayTable(QWidget):
    """Table plus spin boxes choosing the index of every axis except the last two."""

    sliceChanged = Signal(object)  # the 0/1/2-D array currently displayed

    def __init__(self, parent=None):
        super().__init__(parent)
        self._arr: np.ndarray | None = None
        self._spins: list[QSpinBox] = []

        self._slice_bar = QWidget()
        self._slice_layout = QHBoxLayout(self._slice_bar)
        self._slice_layout.setContentsMargins(0, 0, 0, 0)

        self.model = ArrayTableModel(self)
        self.view = QTableView()
        self.view.setModel(self.model)
        self.view.horizontalHeader().setDefaultSectionSize(110)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._slice_bar)
        layout.addWidget(self.view)

    def set_precision(self, p: int) -> None:
        self.model.precision = p

    def set_array(self, arr: np.ndarray | None) -> None:
        self._arr = arr
        self._build_slice_bar()
        self._update()

    def current_slice(self) -> np.ndarray | None:
        if self._arr is None:
            return None
        if self._arr.ndim <= 2 or self._arr.dtype.names:
            return self._arr
        idx = tuple(s.value() for s in self._spins)
        return self._arr[idx]

    def _build_slice_bar(self) -> None:
        while self._slice_layout.count():
            w = self._slice_layout.takeAt(0).widget()
            if w:
                w.deleteLater()
        self._spins.clear()
        arr = self._arr
        show = arr is not None and arr.ndim > 2 and not arr.dtype.names
        self._slice_bar.setVisible(show)
        if not show:
            return
        self._slice_layout.addWidget(QLabel("Slice  arr["))
        for axis in range(arr.ndim - 2):
            spin = QSpinBox()
            spin.setRange(0, arr.shape[axis] - 1)
            spin.setToolTip(f"axis {axis} (size {arr.shape[axis]})")
            spin.valueChanged.connect(self._update)
            self._spins.append(spin)
            self._slice_layout.addWidget(spin)
            self._slice_layout.addWidget(QLabel(","))
        self._slice_layout.addWidget(QLabel(":, :]"))
        self._slice_layout.addStretch()

    def _update(self) -> None:
        sl = self.current_slice()
        self.model.set_array(sl)
        self.sliceChanged.emit(sl)
