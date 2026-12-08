"""Tree browser: one top-level item per open file, children loaded lazily."""

from typing import Any, Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QAbstractItemView, QMenu, QTreeWidget, QTreeWidgetItem

from ..datasets import Dataset
from ..introspect import (
    child_count, dtype_str, is_container, iter_children, preview, shape_str, type_name,
)

COLUMNS = ["Name", "Type", "Shape", "dtype", "Preview"]


def item_texts(obj: Any) -> list[str]:
    """Type, shape, dtype and preview columns (can be computed in a background thread)."""
    return [type_name(obj), shape_str(obj), dtype_str(obj), preview(obj)]


class NodeItem(QTreeWidgetItem):
    def __init__(self, name: str, key: Any, obj: Any, texts: list[str] | None = None):
        super().__init__([name] + (texts if texts is not None else item_texts(obj)))
        self.key = key
        self.obj = obj
        self.dataset: Dataset | None = None  # set on top-level (file) items
        self.populated = False
        if is_container(obj):
            self.setChildIndicatorPolicy(QTreeWidgetItem.ShowIndicator)

    def root(self) -> "NodeItem":
        item = self
        while item.parent() is not None:
            item = item.parent()
        return item

    def path_keys(self) -> tuple:
        """Keys leading from the file's root object to this item."""
        keys, item = [], self
        while isinstance(item, NodeItem) and item.parent() is not None:
            keys.append(item.key)
            item = item.parent()
        return tuple(reversed(keys))

    def path(self) -> str:
        parts, item = [], self
        while isinstance(item, NodeItem):
            parts.append(item.text(0))
            item = item.parent()
        return " / ".join(reversed(parts))


class DataTree(QTreeWidget):
    objectSelected = Signal(object, str)     # (obj, display path)
    pathSelected = Signal(object)            # key path tuple
    datasetSelected = Signal(object)         # Dataset of the selected item
    addRequested = Signal(object, str, object)  # (key path, role, where)
    datasetsToggled = Signal()               # a file's checkbox changed
    closeRequested = Signal(object)          # Dataset to close

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setHeaderLabels(COLUMNS)
        self.setUniformRowHeights(True)
        self.setAlternatingRowColors(True)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.setToolTip("Right-click an item to plot it. Shortcuts: X = use as X axis, "
                        "P = plot in new subplot below, C = plot in new column.\n"
                        "Tick / untick files to include them in the figure.")
        self.max_children = 1000
        self.columns_provider: Callable[[], list[int]] = list
        self.cells_provider: Callable[[], list[tuple[int, int]]] = list
        self._keepalive: list[QTreeWidgetItem] = []
        self.itemExpanded.connect(self._populate)
        self.currentItemChanged.connect(self._on_current_changed)
        self.customContextMenuRequested.connect(self._context_menu)
        self.itemChanged.connect(self._on_item_changed)

    # ------------------------------------------------------------ datasets
    def clear_datasets(self) -> None:
        self.clear()
        self._keepalive.clear()

    def add_dataset(self, ds: Dataset, expand: bool = False) -> None:
        self.add_datasets([ds], expand=expand)

    def add_datasets(self, datasets: list[Dataset], expand: bool = False, progress=None) -> None:
        """Add files at once (resizing the columns only once - fast for many files).

        progress(): optional, called now and then (e.g. to keep the window repainting).
        Texts precomputed in ds.tree_texts (see main_window) are used if present."""
        if not datasets:
            return
        self.blockSignals(True)
        roots = []
        for k, ds in enumerate(datasets):
            root = NodeItem(ds.path.name, None, ds.data, getattr(ds, "tree_texts", None))
            root.dataset = ds
            root.setToolTip(0, str(ds.path))
            root.setFlags(root.flags() | Qt.ItemIsUserCheckable)
            root.setCheckState(0, Qt.Checked if ds.enabled else Qt.Unchecked)
            roots.append(root)
            if progress is not None and k % 500 == 499:
                progress()
        self._keepalive.extend(roots)
        self.addTopLevelItems(roots)
        self.blockSignals(False)
        if progress is not None:
            progress()
        if expand:
            roots[0].setExpanded(True)
        if self.currentItem() is None:
            self.setCurrentItem(roots[0])
        self.header().setResizeContentsPrecision(500)  # sizes from 500 rows, not 13 000
        for col in range(4):
            self.resizeColumnToContents(col)

    def refresh_labels(self) -> None:
        """Top-level texts: file name, or 'subfolder/name' where names repeat."""
        self.blockSignals(True)
        for i in range(self.topLevelItemCount()):
            item = self.topLevelItem(i)
            ds = item.dataset
            item.setText(0, ds.label + ds.path.suffix if ds.label_override else ds.path.name)
        self.blockSignals(False)
        self.resizeColumnToContents(0)

    def remove_dataset(self, ds: Dataset) -> None:
        for i in range(self.topLevelItemCount()):
            item = self.topLevelItem(i)
            if getattr(item, "dataset", None) is ds:
                self.takeTopLevelItem(i)
                return

    def set_all_enabled(self, enabled: bool, only: Dataset | None = None) -> None:
        self.blockSignals(True)
        for i in range(self.topLevelItemCount()):
            item = self.topLevelItem(i)
            on = enabled if only is None else item.dataset is only
            item.dataset.enabled = on
            item.setCheckState(0, Qt.Checked if on else Qt.Unchecked)
        self.blockSignals(False)
        self.datasetsToggled.emit()

    def _on_item_changed(self, item, column: int) -> None:
        ds = getattr(item, "dataset", None)
        if ds is not None and column == 0:
            enabled = item.checkState(0) == Qt.Checked
            if enabled != ds.enabled:
                ds.enabled = enabled
                self.datasetsToggled.emit()

    # ------------------------------------------------------------- content
    def _populate(self, item: QTreeWidgetItem) -> None:
        if not isinstance(item, NodeItem) or item.populated:
            return
        item.populated = True
        if not is_container(item.obj):
            return
        total = child_count(item.obj)
        children = []
        for i, (name, key, child) in enumerate(iter_children(item.obj)):
            if i >= self.max_children:
                break
            children.append(NodeItem(name, key, child))
        if total > self.max_children:
            more = QTreeWidgetItem([f"… {total - self.max_children} more (limit set in Settings)"])
            more.setDisabled(True)
            children.append(more)
        self._keepalive.extend(children)
        item.addChildren(children)
        self.resizeColumnToContents(0)

    def _on_current_changed(self, current, _previous) -> None:
        if isinstance(current, NodeItem):
            self.objectSelected.emit(current.obj, current.path())
            self.pathSelected.emit(current.path_keys())
            self.datasetSelected.emit(current.root().dataset)

    # ------------------------------------------------------------ plotting
    def _context_menu(self, pos) -> None:
        item = self.itemAt(pos)
        if not isinstance(item, NodeItem):
            return
        path = item.path_keys()
        emit = self.addRequested.emit
        menu = QMenu(self)

        cols = self.columns_provider()
        if len(cols) > 1:
            xm = menu.addMenu("Use as X axis for column")
            for c in cols:
                xm.addAction(f"Column {c}", lambda c=c: emit(path, "x", c))
        else:
            menu.addAction("Use as X axis\tX", lambda: emit(path, "x", None))
        menu.addAction("Plot in new subplot below\tP", lambda: emit(path, "y", "new_row"))
        menu.addAction("Plot in new column\tC", lambda: emit(path, "y", "new_col"))
        cells = self.cells_provider()
        if cells:
            sub = menu.addMenu("Plot in subplot")
            for r, c in cells:
                sub.addAction(f"Row {r}, column {c}", lambda rc=(r, c): emit(path, "y", rc))
        menu.addSeparator()
        menu.addAction("Use as file value (heatmap y axis, line colours)",
                       lambda: emit(path, "f", None)).setToolTip(
            "A single number per file, e.g. the field or temperature of the measurement")
        menu.addAction("Add as variable (for expressions)", lambda: emit(path, "none", None))

        ds = item.root().dataset
        if ds is not None and self.topLevelItemCount() > 0:
            menu.addSeparator()
            if self.topLevelItemCount() > 1:
                menu.addAction("Show only this file", lambda: self.set_all_enabled(True, only=ds))
                menu.addAction("Show all files", lambda: self.set_all_enabled(True))
            menu.addAction("Close file", lambda: self.closeRequested.emit(ds))
        menu.exec(self.viewport().mapToGlobal(pos))

    def keyPressEvent(self, event) -> None:
        item = self.currentItem()
        if isinstance(item, NodeItem) and event.modifiers() == Qt.NoModifier:
            actions = {Qt.Key_X: ("x", None), Qt.Key_P: ("y", "new_row"), Qt.Key_C: ("y", "new_col")}
            if event.key() in actions:
                role, where = actions[event.key()]
                self.addRequested.emit(item.path_keys(), role, where)
                return
        super().keyPressEvent(event)
