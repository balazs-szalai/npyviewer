"""Main application window."""

import threading
import time
from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import QEventLoop, QSettings, Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QFileDialog, QHBoxLayout, QLabel, QListView, QMainWindow,
    QMessageBox, QInputDialog, QProgressBar, QProgressDialog, QSizePolicy, QSplitter, QToolButton,
    QTreeView, QWidget,
)

from . import __version__, procload, procpool
from .datasets import Dataset, consolidate, natural_key, numpy_files_in, unique_labels
from .export import export_script
from .figures import FigureStore, describe, same_figure, snapshot, variables_of
from .loader import load_many
from .evaluation import Cancelled, Evaluator
from .render import aggregate_key, aggregate_requests, compute_aggregate, xs_for
from .render import _file_values as file_values
from .plotspec import evaluate_all, from_json, to_json
from .settings import Settings
from .settings_dialog import SettingsDialog
from .widgets import FIGURE, DataTree, DetailPanel, PlotSetup
from .widgets.user_dialogs import PackagesDialog, UserFunctionsDialog, apply_user_functions
from .widgets.data_tree import item_texts

FILE_FILTER = "NumPy files (*.npy *.npz);;All files (*)"


def _human_size(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return str(n)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.settings = Settings.load()
        self.evaluator = Evaluator(self.settings.compute_threads)
        procpool.configure(self.settings.processes())  # helper processes start in the background
        self._job = None
        self._job_meta = ([], None, 0.0)
        self._busy = None  # progress dialog kept open while many files are being set up
        self._busy_pumped = 0.0
        self._want_redraw = False
        self._poll = QTimer(self)
        self._poll.timeout.connect(self._poll_job)
        self._job_applied = True
        self._agg_task = None        # background averaging, see _start_figure_phase
        self._agg_cache: dict = {}   # averaged curves, see _start_figure_phase
        self._agg_previous: set = set()
        self._last_compute_note = ""
        self.datasets: list[Dataset] = []
        self.current: Dataset | None = None  # file of the item selected in the tree

        self.tree = DataTree()
        self.tree.max_children = self.settings.max_children
        self.detail = DetailPanel()
        self.detail.set_precision(self.settings.float_precision)
        self.tree.objectSelected.connect(self.detail.show_object)

        self.plot_setup = PlotSetup()
        self.plot_setup.root_provider = lambda: self.current.data if self.current else None
        self.plot_setup.expression_tester = self._try_expression
        self.plot_setup.layout_provider = lambda: self.detail.figure.layout
        self.detail.figure.variables_provider = lambda: self.plot_setup.vars
        self.detail.figure.layout_changed = self.plot_setup._rebuild
        self.tree.columns_provider = self.plot_setup.columns
        self.tree.cells_provider = self.plot_setup.cells
        self.tree.pathSelected.connect(self.plot_setup.set_selection)
        self.tree.datasetSelected.connect(self._on_dataset_selected)
        self.tree.addRequested.connect(self._on_add_requested)
        self.tree.datasetsToggled.connect(self._update_figure)
        self.tree.closeRequested.connect(self.close_dataset)
        self.plot_setup.changed.connect(self._update_figure)
        self.detail.figure.exportRequested.connect(self.export_figure_script)
        self.detail.figure.options_handler = lambda: self._update_figure(redraw=True)
        self.detail.figure.helpRequested.connect(self.show_help)
        self.plot_setup.helpRequested.connect(self.show_help)
        self.help_window = None
        self.figures = FigureStore()
        self._figure_name: str | None = None  # name of the saved figure last saved / loaded

        self.left_splitter = QSplitter(Qt.Vertical)
        self.left_splitter.addWidget(self.tree)
        self.left_splitter.addWidget(self.plot_setup)
        self.left_splitter.setSizes([450, 300])

        self.splitter = QSplitter(Qt.Horizontal)
        self.splitter.addWidget(self.left_splitter)
        self.splitter.addWidget(self.detail)
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 2)
        self.splitter.setSizes([520, 780])
        self.setCentralWidget(self.splitter)

        self._build_actions()
        self._build_progress()
        self.setAcceptDrops(True)
        self.resize(1300, 800)
        self._restore_window_state()
        self._update_title()
        error = apply_user_functions()
        if error:
            QTimer.singleShot(0, lambda: self.statusBar().showMessage(
                "Your user functions have an error and are not used - Tools → User functions", 15000))
        if self.settings.remember_plot:
            self.plot_setup.set_variables(from_json(QSettings().value("plot/variables", "[]", type=str)))
        self.detail.show_message(
            "Open .npy / .npz files (Ctrl+O), a whole folder (Ctrl+Shift+O),\n"
            "or drop files onto this window."
        )

    # ------------------------------------------------------------- UI setup
    def _build_actions(self) -> None:
        def act(text, slot, shortcut=None, tip=""):
            a = QAction(text, self, triggered=slot)
            if shortcut is not None:
                a.setShortcut(shortcut)
            a.setToolTip(tip or text.replace("&", "").rstrip("…"))
            return a

        self.act_open = act("&Open…", self.open_dialog, QKeySequence.Open, "Open file(s), replacing the open ones")
        self.act_add = act("&Add files…", self.add_dialog, QKeySequence("Ctrl+Shift+A"), "Add file(s) to the open ones")
        self.act_add_folder = act("Add f&olders…", self.add_folder_dialog, QKeySequence("Ctrl+Shift+F"),
                                  "Add all .npy / .npz files in one or more folders (optionally with subfolders)")
        self.act_folder = act("Open &folder…", self.open_folder_dialog, QKeySequence("Ctrl+Shift+O"),
                              "Open all .npy / .npz files in a folder, replacing the open files")
        self.act_reload = act("&Reload", self.reload, QKeySequence.Refresh, "Reload all files from disk")
        self.act_close_all = act("&Close all", self.close_all)
        self.act_pickle = QAction("Allow pickle", self, checkable=True)
        self.act_pickle.setChecked(self.settings.allow_pickle)
        self.act_pickle.setToolTip("Load pickled Python objects (dicts, lists…). Only for files you trust.")
        self.act_pickle.toggled.connect(self._on_pickle_toggled)
        self.act_export = act("&Export figure as Python script…", self.export_figure_script,
                              QKeySequence("Ctrl+E"), "Save a standalone script that draws the current figure")
        self.act_settings = act("&Settings…", self.open_settings)
        self.act_quit = act("&Quit", self.close, QKeySequence("Ctrl+Q"))
        self.act_save_figure = act("&Save figure as…", self.save_figure_as, QKeySequence("Ctrl+Shift+S"),
                                   "Save the current figure (plot setup and figure options) under a name")
        self.act_manage_figures = act("&Manage saved figures…", self.manage_figures, None,
                                      "Load, rename, delete, export or import saved figures")
        self.act_help = act("&Help", lambda: self.show_help(), QKeySequence(Qt.Key_F1),
                            "User guide: how everything works (F1)")
        self.act_keys = act("&Keyboard shortcuts", lambda: self.show_help("keys"))
        self.act_about = act("&About NPY Viewer", self.show_about)
        self.act_user_functions = act("&User functions…", self.open_user_functions, QKeySequence("Ctrl+U"),
                                      "Your own Python functions and imports for expressions")
        self.act_group_params = act("&Group parameters…", self.open_group_params, QKeySequence("Ctrl+G"),
                                    "Per-group values of gparam(...) in expressions, e.g. fit start values")
        self.act_packages = act("Install Python &packages…", self.open_packages, None,
                                "Install extra packages such as scipy into the viewer's Python")

        file_menu = self.menuBar().addMenu("&File")
        for a in (self.act_open, self.act_add, self.act_folder, self.act_add_folder, None, self.act_reload,
                  self.act_close_all, None, self.act_export, None, self.act_settings, None, self.act_quit):
            file_menu.addSeparator() if a is None else file_menu.addAction(a)

        self.figures_menu = self.menuBar().addMenu("F&igures")
        self.figures_menu.aboutToShow.connect(self._fill_figures_menu)
        self._fill_figures_menu()
        self.plot_setup.set_figures_menu(self.figures_menu)

        tools_menu = self.menuBar().addMenu("&Tools")
        tools_menu.addAction(self.act_user_functions)
        tools_menu.addAction(self.act_group_params)
        tools_menu.addAction(self.act_packages)

        help_menu = self.menuBar().addMenu("&Help")
        self.act_help.setText("&User guide")
        for a in (self.act_help, self.act_keys, None, self.act_about):
            help_menu.addSeparator() if a is None else help_menu.addAction(a)

        tb = self.addToolBar("Main")
        tb.setObjectName("main_toolbar")
        tb.setMovable(False)
        for a in (self.act_open, self.act_add, self.act_folder, self.act_add_folder, self.act_reload, None,
                  self.act_pickle, None, self.act_settings):
            tb.addSeparator() if a is None else tb.addAction(a)
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        tb.addWidget(spacer)
        help_tb = QAction("Help", self, triggered=lambda: self.show_help())
        help_tb.setToolTip("User guide: how everything works (F1)")
        tb.addAction(help_tb)

    def _build_progress(self) -> None:
        """Status bar: file information, and progress of long computations with Cancel."""
        self._status_label = QLabel()
        self.statusBar().addWidget(self._status_label, 1)
        self._progress = QWidget()
        lay = QHBoxLayout(self._progress)
        lay.setContentsMargins(0, 0, 0, 0)
        self._progress_label = QLabel()
        self._progress_bar = QProgressBar()
        self._progress_bar.setMaximumWidth(180)
        self._progress_bar.setTextVisible(False)
        cancel = QToolButton()
        cancel.setText("Cancel")
        cancel.setAutoRaise(True)
        cancel.setToolTip("Stop computing; the figure keeps showing the previous state")
        cancel.clicked.connect(self._cancel_job)
        for w in (self._progress_label, self._progress_bar, cancel):
            lay.addWidget(w)
        self.statusBar().addPermanentWidget(self._progress)
        self._progress.hide()

    def _update_title(self) -> None:
        n = len(self.datasets)
        name = self.datasets[0].path.name if n == 1 else f"{n} files" if n else ""
        self.setWindowTitle(f"{name} - NPY Viewer" if name else "NPY Viewer")

    def _update_status(self, seconds: float | None = None) -> None:
        if seconds is not None:
            self._load_seconds = seconds
        seconds = getattr(self, "_load_seconds", None)
        n = len(self.datasets)
        if not n:
            self._status_label.setText("")
            return
        total = sum(d.size_bytes for d in self.datasets)
        where = str(self.datasets[0].path) if n == 1 else f"{n} files ({sum(d.enabled for d in self.datasets)} in figure)"
        parts = [where, _human_size(total)]
        if seconds is not None:
            threads = self.settings.load_threads
            helpers = getattr(self, "_loaded_by_helpers", 0)
            how = (f" ({helpers} helper process{'es' * (helpers != 1)})" if helpers else
                   f" ({threads} at a time)" if n > 1 and threads > 1 else "")
            parts.append(f"loaded in {seconds:.2f} s" + how)
        if self.settings.allow_pickle:
            parts.append("pickle on")
        # a permanent field: temporary messages (showMessage) cover it and it comes back
        self._status_label.setText("  •  ".join(parts))

    # -------------------------------------------------------------- opening
    def open_dialog(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Open NumPy file(s)", self._start_dir(), FILE_FILTER)
        if paths:
            self.open_files(paths)

    def add_dialog(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Add NumPy file(s)", self._start_dir(), FILE_FILTER)
        if paths:
            self.open_files(paths, replace=False)

    def open_folder_dialog(self) -> None:
        self._folder_dialog(replace=True)

    def add_folder_dialog(self) -> None:
        self._folder_dialog(replace=False)

    def _folder_dialog(self, replace: bool) -> None:
        if replace:  # one folder, native dialog
            folder = QFileDialog.getExistingDirectory(self, "Open all NumPy files in folder", self._start_dir())
            folders = [Path(folder)] if folder else []
        else:  # several folders (Qt's dialog: the native one can only pick one)
            folders = self._choose_folders("Add all NumPy files in folders  (Ctrl/Shift-click to select several)")
        if folders:
            files = self._files_from_folders(folders)
            if files:
                self.open_files(files, replace=replace)

    def _choose_folders(self, title: str) -> list[Path]:
        """Folder dialog that allows selecting several folders.

        The native Windows dialog can only pick one folder, so this uses Qt's own.
        """
        dlg = QFileDialog(self, title, self._start_dir())
        dlg.setFileMode(QFileDialog.Directory)
        dlg.setOption(QFileDialog.DontUseNativeDialog, True)
        dlg.setOption(QFileDialog.ShowDirsOnly, True)
        for view in dlg.findChildren(QAbstractItemView):
            if isinstance(view, (QListView, QTreeView)) and view.objectName() in ("listView", "treeView"):
                view.setSelectionMode(QAbstractItemView.ExtendedSelection)
        if not dlg.exec():
            return []
        return [Path(p) for p in dlg.selectedFiles() if Path(p).is_dir()]

    def _files_from_folders(self, folders: list[Path]) -> list[Path]:
        """The .npy / .npz files of the folders; asks once whether to include subfolders."""
        folders = sorted(dict.fromkeys(Path(f) for f in folders), key=lambda f: [natural_key(Path(x)) for x in f.parts])
        direct, everything = [], []
        for folder in folders:
            direct += numpy_files_in(folder)
            everything += numpy_files_in(folder, recursive=True)
        direct = list(dict.fromkeys(direct))
        everything = list(dict.fromkeys(everything))  # nested selections give duplicates
        nested = len(everything) - len(direct)
        if nested == 0:
            if not direct:
                where = folders[0] if len(folders) == 1 else f"the {len(folders)} selected folders"
                QMessageBox.information(self, "No files", f"No .npy / .npz files in\n{where}")
            return direct
        subfolders = len({p.parent for p in everything} - set(folders))
        choice = self._ask_subfolders(folders, len(direct), nested, subfolders)
        return {"direct": direct, "all": everything}.get(choice, [])

    def _ask_subfolders(self, folders: list[Path], n_direct: int, n_nested: int, n_subfolders: int) -> str | None:
        """'direct', 'all' or None (cancel)."""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Question)
        box.setWindowTitle("Include subfolders?")
        here = f"{n_direct} file{'s' * (n_direct != 1)} directly" if n_direct else "no files directly"
        who = (f"<b>{folders[0].name}</b> contains" if len(folders) == 1
               else f"The {len(folders)} selected folders contain")
        box.setText(f"{who} {here} and {n_nested} more in "
                    f"{n_subfolders} subfolder{'s' * (n_subfolders != 1)}.")
        total = n_direct + n_nested
        if total > 300:
            box.setInformativeText(f"Including subfolders loads {total} files, which may take a while.")
        only = box.addButton("Only these folders" if len(folders) > 1 else "Only this folder",
                             QMessageBox.AcceptRole) if n_direct else None
        sub = box.addButton("Include subfolders", QMessageBox.AcceptRole)
        box.addButton(QMessageBox.Cancel)
        box.setDefaultButton(only or sub)
        box.exec()
        clicked = box.clickedButton()
        return "direct" if clicked is only and only is not None else "all" if clicked is sub else None

    def _relabel(self) -> None:
        """Make labels unique (adds the subfolder where file names repeat)."""
        for ds, label in zip(self.datasets, unique_labels([d.path for d in self.datasets])):
            ds.label_override = "" if label == ds.path.stem else label
        self.tree.refresh_labels()

    def _start_dir(self) -> str:
        return str(self.datasets[-1].path.parent) if self.datasets else ""

    def open_file(self, path) -> None:
        self.open_files([path])

    def open_files(self, paths, replace: bool = True) -> None:
        paths = [Path(p) for p in paths]
        if not replace:
            already = {d.path.resolve() for d in self.datasets}
            paths = [p for p in paths if p.resolve() not in already]
        self._cancel_job()
        new, seconds = self._load_paths(paths)
        try:
            if not new and not replace:
                return
            if replace:
                self.datasets = []
                self.tree.clear_datasets()
                self.current = None
                self.evaluator.forget()
            expand = len(self.datasets) + len(new) == 1
            self.datasets.extend(new)
            self.tree.add_datasets(new, expand=expand, progress=self._pump_busy)
            self._pump_busy()
            self._relabel()
            if not self.datasets:
                self.detail.show_message("No file loaded.")
            self._update_title()
            self._update_status(seconds)
            self._pump_busy()
        finally:
            self._done_busy()
        self._update_figure()

    def reload(self) -> None:
        if not self.datasets:
            return
        enabled = {d.path: d.enabled for d in self.datasets}
        current = self.current.path if self.current else None
        self._cancel_job()
        new, seconds = self._load_paths([d.path for d in self.datasets])
        try:
            self.datasets = new
            self.evaluator.forget()  # the data may have changed
            self.tree.clear_datasets()
            self.current = None
            for ds in new:
                ds.enabled = enabled.get(ds.path, True)
            self.tree.add_datasets(new, expand=len(new) == 1, progress=self._pump_busy)
            for i in range(self.tree.topLevelItemCount()):  # re-expand the file that was selected
                item = self.tree.topLevelItem(i)
                if len(new) > 1 and item.dataset.path == current:
                    item.setExpanded(True)
            self._pump_busy()
            self._relabel()
            self._update_title()
            self._update_status(seconds)
        finally:
            self._done_busy()
        self._update_figure()

    def close_dataset(self, ds: Dataset) -> None:
        if ds in self.datasets:
            self.datasets.remove(ds)
            self.evaluator.forget()  # frees the closed file's rows (the rest is recomputed)
            self.tree.remove_dataset(ds)
            self._relabel()
            if self.current is ds:
                self.current = self.datasets[0] if self.datasets else None
            if not self.datasets:
                self.detail.show_message("No file loaded.")
            self._update_title()
            self._update_status()
            self._update_figure()

    def close_all(self) -> None:
        self.evaluator.forget()
        self.datasets = []
        self.current = None
        self.tree.clear_datasets()
        self.detail.show_message("No file loaded.")
        self._update_title()
        self._update_status()
        self._update_figure()

    def _load_paths(self, paths: list[Path]) -> tuple[list[Dataset], float]:
        """Load files in parallel; asks about pickle at most once; collects errors.

        Returns the datasets (in the order of `paths`) and the wall time in seconds.
        """
        t0 = time.perf_counter()
        paths = [Path(p) for p in paths]
        workers = max(1, self.settings.load_threads)
        progress = None
        if len(paths) > 3:
            progress = QProgressDialog("Loading files…", "Cancel", 0, len(paths), self)
            progress.setWindowModality(Qt.WindowModal)
            progress.setMinimumDuration(400)
        loaded_count = [0]

        def on_progress(done, total):
            if progress is not None:
                n = loaded_count[0] + done
                progress.setValue(min(n, len(paths)))
                helpers = getattr(self, "_loaded_by_helpers", 0)
                progress.setLabelText(f"Loaded {n} / {len(paths)} files"
                                      + (f"  ({helpers} helper process{'es' * (helpers != 1)})" if helpers else
                                         f"  ({workers} at a time)" if workers > 1 else ""))
            QApplication.processEvents()

        def cancelled():
            return progress is not None and progress.wasCanceled()

        results, errors = [None] * len(paths), []
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self._loaded_by_helpers = 0
            if procload.worth_it(len(paths), self.settings.load_options()):  # in the helper processes
                self._loaded_by_helpers = procpool.get_pool().ready
                batch = procload.load_many(paths, self.settings.load_options(),
                                           on_progress=on_progress, cancelled=cancelled)
            else:
                batch = load_many(paths, self.settings.load_options(), workers,
                                  on_progress=on_progress, cancelled=cancelled)
            results = batch.results
            errors += [(i, msg) for i, msg in batch.errors]
            need = batch.need_pickle
            if need and not batch.cancelled:
                QApplication.restoreOverrideCursor()
                ok = self._confirm_pickle(paths[need[0]], batch=len(paths) > 1, count=len(need))
                QApplication.setOverrideCursor(Qt.WaitCursor)
                if ok:  # second pass: only the files that need pickle
                    loaded_count[0] = len(paths) - len(need)
                    if procload.worth_it(len(need), self.settings.load_options(allow_pickle=True)):
                        again = procload.load_many(paths, self.settings.load_options(allow_pickle=True),
                                                   indices=need, on_progress=on_progress, cancelled=cancelled)
                    else:
                        again = load_many(paths, self.settings.load_options(allow_pickle=True), workers,
                                          indices=need, on_progress=on_progress, cancelled=cancelled)
                    for i in need:
                        results[i] = again.results[i]
                    errors += again.errors
                else:
                    errors += [(i, "contains pickled Python objects - tick 'Allow pickle' to load it")
                               for i in need]
        finally:
            QApplication.restoreOverrideCursor()
            if progress is not None:
                progress.close()

        loaded = [Dataset(r.path, r.data, r.size_bytes, pickled=r.used_pickle) for r in results if r is not None]
        results = batch = again = None  # the datasets now hold the only references (lets consolidation free memory)
        if len(loaded) > 1:
            self._consolidate(loaded)
        if errors:
            errors.sort()
            lines = [f"{paths[i].name}: {msg}" for i, msg in errors]
            more = f"\n… and {len(lines) - 20} more" if len(lines) > 20 else ""
            QMessageBox.warning(self, "Could not load some files" if loaded else "Could not load file",
                                "\n".join(lines[:20]) + more)
        return loaded, time.perf_counter() - t0

    def _consolidate(self, loaded: list[Dataset]) -> None:
        """Stack same-shaped arrays of the files (datasets.consolidate) and prepare
        the tree's texts - in the background, with a progress dialog that can be
        skipped (the data stays valid either way, only the speed-up is lost).

        The dialog stays open as self._busy ("Preparing the file list...") until
        open_files / reload have built the tree; _done_busy() closes it."""
        state = {"done": 0, "total": 0, "cancel": False, "finished": threading.Event(), "texts": 0}

        def progress(done, total):
            state["done"], state["total"] = done, total

        def run():
            try:
                consolidate(loaded, cancelled=lambda: state["cancel"], progress=progress,
                            workers=max(1, min(4, self.settings.load_threads)))
                for k, ds in enumerate(loaded):  # tree texts (previews) here, not in the GUI thread
                    ds.tree_texts = item_texts(ds.data)
                    state["texts"] = k + 1
            finally:
                state["finished"].set()

        threading.Thread(target=run, name="npyviewer-stack", daemon=True).start()
        if len(loaded) < 2000 and state["finished"].wait(0.3):
            return  # quick: no dialog
        dialog = QProgressDialog("Arranging same-shaped arrays of the files for fast computing…",
                                 "Skip", 0, 100, self)
        dialog.setWindowTitle("NPY Viewer")
        dialog.setWindowModality(Qt.WindowModal)
        dialog.setMinimumDuration(0)
        dialog.setAutoClose(False)
        dialog.setAutoReset(False)
        self._busy, self._busy_pumped = dialog, 0.0
        while not state["finished"].wait(0.03):
            if state["texts"]:
                dialog.setCancelButton(None)
                dialog.setMaximum(len(loaded))
                dialog.setValue(state["texts"])
                dialog.setLabelText("Preparing the file list…")
            elif state["total"]:
                dialog.setMaximum(state["total"])
                dialog.setValue(min(state["done"], state["total"]))
                dialog.setLabelText(f"Arranging same-shaped arrays for fast computing…\n"
                                    f"{state['done']} / {state['total']} arrays")
            if dialog.wasCanceled():
                state["cancel"] = True
            QApplication.processEvents()
        dialog.setCancelButton(None)
        dialog.setMaximum(0)  # busy indicator while the tree is built
        dialog.setLabelText("Preparing the file list…")
        QApplication.processEvents()

    def _pump_busy(self) -> None:
        """Keep the window (and the busy dialog) repainting during long GUI-thread work."""
        if self._busy is None:
            return
        now = time.perf_counter()
        if now - self._busy_pumped > 0.03:
            self._busy_pumped = now
            QApplication.processEvents(QEventLoop.ExcludeUserInputEvents)

    def _done_busy(self) -> None:
        if self._busy is not None:
            self._busy.close()
            self._busy.deleteLater()
            self._busy = None

    def _confirm_pickle(self, path: Path, batch: bool = False, count: int = 1) -> bool:
        """Returns True if the file(s) should be loaded with pickle this time."""
        if not self.settings.ask_on_pickle:
            return False
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Question)
        box.setWindowTitle("File contains Python objects")
        if count > 1:
            box.setText(f"<b>{count} files</b> (e.g. {path.name}) contain pickled Python objects (e.g. a dict).")
        else:
            box.setText(f"<b>{path.name}</b> contains pickled Python objects (e.g. a dict).")
        box.setInformativeText(
            "Loading it runs the unpickler, which can execute code. Only continue "
            "if you trust where the file came from."
            + ("\n\nYour answer applies to all files being opened now." if batch else "")
        )
        once = box.addButton("Load", QMessageBox.AcceptRole)
        always = box.addButton("Always allow", QMessageBox.AcceptRole)
        box.addButton(QMessageBox.Cancel)
        box.setDefaultButton(once)
        box.exec()
        clicked = box.clickedButton()
        if clicked is always:
            self.act_pickle.blockSignals(True)
            self.act_pickle.setChecked(True)
            self.act_pickle.blockSignals(False)
            self.settings.allow_pickle = True
            self.settings.save()
        return clicked in (once, always)

    # ------------------------------------------------------------ plotting
    def _on_dataset_selected(self, ds: Dataset | None) -> None:
        if ds is not self.current:
            self.current = ds
            self._update_figure(redraw=False)

    def _on_add_requested(self, path, role: str, where) -> None:
        self.plot_setup.add_variable(path=path, role=role, where=where)
        if role in ("x", "y", "f"):
            self.detail.setCurrentIndex(FIGURE)

    def _update_figure(self, redraw: bool = True) -> None:
        """Recompute what changed (in the background, in parallel) and update the figure.

        Two phases, both cached: 1) the variables of every file (evaluation.py),
        2) the curves averaged over files (render.compute_aggregate); then drawing.
        """
        variables = list(self.plot_setup.vars)
        if redraw and self.settings.remember_plot:
            QSettings().setValue("plot/variables", to_json(variables))
        included = [d for d in self.datasets if d.enabled]
        cur = self.current if self.current in self.datasets else (included[0] if included else None)
        self._cancel_job()  # anything still running is outdated (finished results are kept)
        self._agg_task = None
        self._want_redraw = self._want_redraw or redraw
        # all loaded files are computed (ticking only selects rows); fmean & co. use the ticked ones
        self._job = self.evaluator.start(variables, list(self.datasets), prune=True, population=included)
        self._job_meta = (included, cur, time.perf_counter())
        self._job_applied = False
        # small computations: wait a moment and update at once (no flicker); longer
        # ones continue in the background with a progress bar in the status bar
        if self._job.finished.wait(0.15):
            self._job_applied = True
            if self._job.total:
                self._set_compute_details(self._job, time.perf_counter() - self._job_meta[2])
            self._apply_job()
        if not (self._job_applied and self._agg_task is None):
            self._poll.start(40)

    def _show_progress(self, text: str, done: int, total: int) -> None:
        self._progress_bar.setMaximum(max(total, 1))
        self._progress_bar.setValue(min(done, total))
        self._progress_label.setText(text)
        self._progress.show()

    def _poll_job(self) -> None:
        job, task = self._job, self._agg_task
        now = time.perf_counter()
        if job is not None and not self._job_applied:          # phase 1: variables
            elapsed = now - self._job_meta[2]
            if not job.is_finished:
                if elapsed > 0.25:  # only for computations that take a while
                    self._show_progress(f"Computing {job.done} / {job.total}", job.done, job.total)
                return
            self._job_applied = True
            self._progress.hide()
            if job.cancelled:
                self._poll.stop()
                self.statusBar().showMessage("Computation cancelled - the figure shows the previous state", 6000)
                return
            wall = max(getattr(job, "finished_at", now) - self._job_meta[2], 1e-9)
            if job.total:
                self._set_compute_details(job, wall)
            if elapsed > 0.25:
                self._last_compute_note = (
                    f"Computed {job.total} value{'s' * (job.total != 1)} in {wall:.1f} s - "
                    f"on average {job.cpu_seconds / wall:.1f} of {self._cores_text(job)} busy")
                self.statusBar().showMessage(self._last_compute_note, 10000)
            self._apply_job()
            if self._agg_task is None:
                self._poll.stop()
            return
        if task is not None:                                    # phase 2: averages over files
            if not task["done"].is_set():
                if now - task["started"] > 0.25:
                    self._show_progress(f"Averaging {task['counter'][0]} / {task['total']} files",
                                        task["counter"][0], task["total"])
                return
            self._agg_task = None
            self._poll.stop()
            self._progress.hide()
            self._finish_figure_phase(task)
            return
        self._poll.stop()

    def open_user_functions(self) -> None:
        def applied():
            self.plot_setup.changed.emit()  # expressions using them are recomputed
        UserFunctionsDialog(self, on_applied=applied).exec()

    def open_group_params(self) -> None:
        from .widgets.group_params import GroupParamsDialog
        if getattr(self, "_group_params", None) is None:
            self._group_params = GroupParamsDialog(lambda: self.plot_setup.vars, self.plot_setup.changed.emit, self)
        job = self._job
        self._group_params.refresh(job.group_parameters() if job is not None and job.is_finished else {})
        self._group_params.show()
        self._group_params.raise_()

    def open_packages(self) -> None:
        PackagesDialog(self).exec()

    def _cores_text(self, job) -> str:
        pool = procpool.get_pool()
        if getattr(job, "used_processes", False) and pool is not None:
            return f"{self.evaluator.workers} threads + {pool.ready} helper processes"
        return f"{self.evaluator.workers} threads"

    def _set_compute_details(self, job, wall: float) -> None:
        """Tooltip of the status bar: how each variable was computed, and where the time went."""
        lines = [f"<b>Last computation</b> ({len(job.datasets)} files): {wall:.2f} s",
                 f"parallel work: {job.cpu_seconds:.2f} s of CPU on {self._cores_text(job)}",
                 f"single-threaded bookkeeping: {job.serial_seconds:.2f} s", ""]
        for name, mode in job.modes.items():
            lines.append(f"<b>{name}</b>: {mode}")
        self.statusBar().setToolTip("<br>".join(lines))

    def _cancel_job(self) -> None:
        if self._job is not None and not self._job.is_finished:
            self._job.cancelled = True
        if self._agg_task is not None:
            self._agg_task["cancel"] = True

    def _apply_job(self) -> None:
        job = self._job
        included, cur, _ = self._job_meta
        current_values = job.values(cur) if cur is not None else evaluate_all(job.public_variables, None)
        all_results = [(d.label, job.values(d)) for d in included]
        self.plot_setup.show_results(current_values, all_results)
        if getattr(self, "_group_params", None) is not None and self._group_params.isVisible():
            self._group_params.refresh(job.group_parameters())
        if self._want_redraw:
            self._start_figure_phase(job, included, all_results)

    # ------------------------------------------------- phase 2: averages
    def _start_figure_phase(self, job, included, all_results) -> None:
        """Averaged curves the figure needs: from the cache, or computed in the background."""
        opts = self.detail.figure.options()
        sig_of = dict(zip((v.name for v in job.public_variables), job.public_sigs))
        files = tuple(id(d) for d in included)
        plan = []  # (cache key, key within these results, var, xvar, fvar)
        for var, xvar, fvar in aggregate_requests(job.public_variables):
            name_key = aggregate_key(var, xvar, fvar, opts)
            uses_f = fvar is not None and var.display == "mean_by_f"
            key = (name_key, sig_of.get(var.name), sig_of.get(xvar.name) if xvar is not None else None,
                   sig_of.get(fvar.name) if uses_f else None, files)
            plan.append((key, name_key, var, xvar, fvar))
        missing = [p for p in plan if p[0] not in self._agg_cache]
        task = {"plan": plan, "variables": job.public_variables, "results": all_results, "done": threading.Event(),
                "counter": [0, 0.0], "total": len(included) * len(missing), "cancel": False,
                "computed": {}, "error": None, "started": time.perf_counter()}
        if not missing:
            task["done"].set()
            self._finish_figure_phase(task)
            return
        fvar = next((v for v in job.public_variables if v.role == "f"), None)

        def work():
            try:
                fvals, _ = file_values(fvar, all_results)
                accumulate = self.evaluator.parallel_accumulate(task["counter"], lambda: task["cancel"])
                for key, _, var, xvar, fv in missing:
                    if task["cancel"]:
                        return
                    xs = xs_for(all_results, xvar)
                    task["computed"][key] = compute_aggregate(var, all_results, xs, fvals, fv, opts, accumulate)
            except Cancelled:
                pass
            except Exception as e:  # noqa: BLE001 - shown in the status bar
                task["error"] = e
            finally:
                task["done"].set()

        threading.Thread(target=work, name="npyviewer-averages", daemon=True).start()
        if task["done"].wait(0.15):
            self._finish_figure_phase(task)
        else:
            self._agg_task = task
            self._poll.start(40)

    def _finish_figure_phase(self, task) -> None:
        if task["cancel"]:
            return
        if task["error"] is not None:
            self.statusBar().showMessage(f"Averaging failed: {task['error']}", 10000)
        self._agg_cache.update(task["computed"])
        used = {p[0] for p in task["plan"]}
        keep = used | self._agg_previous
        self._agg_cache = {k: v for k, v in self._agg_cache.items() if k in keep}
        self._agg_previous = used
        prepared = {p[1]: self._agg_cache[p[0]] for p in task["plan"] if p[0] in self._agg_cache}
        elapsed = time.perf_counter() - task["started"]
        if task["computed"] and elapsed > 0.25:
            files = task["total"]
            note = (f"Averaged {files} files in {elapsed:.1f} s - on average "
                    f"{task['counter'][1] / elapsed:.1f} of {self.evaluator.workers} threads busy")
            self.statusBar().showMessage((self._last_compute_note + "  |  " if self._last_compute_note else "") + note, 10000)
        self._last_compute_note = ""
        self._want_redraw = False
        self.detail.figure.set_content(task["variables"], task["results"], prepared)
        self._update_status()

    def _compute_now(self, variables, datasets) -> list[tuple[str, dict]]:
        """Values for these files right away (uses and fills the cache)."""
        job = self.evaluator.compute(variables, datasets)
        return [(d.label, job.values(d)) for d in datasets]

    def _try_expression(self, upto, expr: str):
        included = [d for d in self.datasets if d.enabled]
        ds = self.current if self.current in self.datasets else (included[0] if included else None)
        return self.evaluator.try_expression(upto, expr, ds, population=included)

    def export_figure_script(self) -> None:
        included = [d for d in self.datasets if d.enabled]
        variables = self.plot_setup.vars
        if not included or not any(v.role == "y" for v in variables):
            QMessageBox.information(self, "Nothing to export",
                                    "Open a file and plot something first - the script draws the current figure.")
            return
        first = included[0].path
        default = first.with_name(f"{first.stem}_figure.py" if len(included) == 1 else f"{first.parent.name}_figure.py")
        path, _ = QFileDialog.getSaveFileName(self, "Export figure as Python script", str(default),
                                              "Python script (*.py)")
        if not path:
            return
        fv = self.detail.figure
        fv.wait_drawn()
        text = export_script(
            variables, included,
            self._compute_now(variables, included),
            fv.options(),
            allow_pickle=any(d.pickled for d in included) or self.settings.allow_pickle,
            encoding=self.settings.encoding,
            figsize=tuple(fv.figure.get_size_inches()),
        )
        try:
            Path(path).write_text(text, encoding="utf-8")
        except OSError as e:
            QMessageBox.critical(self, "Could not save", f"{path}\n\n{e}")
            return
        self.statusBar().showMessage(f"Exported figure script to {path}", 8000)

    # ------------------------------------------------------- saved figures
    def _current_figure(self) -> dict:
        return snapshot(self.plot_setup.vars, self.detail.figure.options_dict())

    @staticmethod
    def _has_plot(entry: dict) -> bool:
        return any(v.get("role") == "y" for v in entry.get("variables", []))

    def _fill_figures_menu(self) -> None:
        menu = self.figures_menu
        menu.clear()
        menu.addAction(self.act_save_figure)
        names = self.figures.names()
        if names:
            menu.addSeparator()
            current = self.figures.find_same(self._current_figure())
            for name in names[:15]:
                entry = self.figures.get(name) or {}
                action = menu.addAction(name, lambda n=name: self.load_figure(n))
                action.setToolTip(describe(entry))
                action.setCheckable(True)
                action.setChecked(name == current)  # tick = what is shown now
            if len(names) > 15:
                menu.addAction(f"… {len(names) - 15} more (Manage)", self.manage_figures)
            menu.setToolTipsVisible(True)
        menu.addSeparator()
        menu.addAction(self.act_manage_figures)

    def save_figure_as(self) -> bool:
        current = self._current_figure()
        if not self._has_plot(current):
            QMessageBox.information(self, "Nothing to save", "Plot something first - a saved figure "
                                    "stores the plot setup and the figure options.")
            return False
        same = self.figures.find_same(current)
        if same:
            default = same
        elif self._figure_name and self.figures.get(self._figure_name) is not None:
            default = self._figure_name  # saving changes of a loaded figure
        else:
            ys = [v["name"] for v in current["variables"] if v.get("role") == "y"]
            default = self.figures.unique_name(", ".join(ys)[:40] or "Figure")
        name, ok = QInputDialog.getText(self, "Save figure", "Name of the figure:", text=default)
        name = name.strip()
        if not ok or not name:
            return False
        existing = self.figures.get(name)
        if existing is not None and not same_figure(existing, current):
            if QMessageBox.question(self, "Replace figure?",
                                    f"There is already a saved figure called “{name}”. Replace it?") != QMessageBox.Yes:
                return False
        self.figures.put(name, current)
        self._figure_name = name
        self.statusBar().showMessage(f"Saved figure “{name}”", 6000)
        return True

    def load_figure(self, name: str) -> bool:
        entry = self.figures.get(name)
        if entry is None:
            return False
        current = self._current_figure()
        if self._has_plot(current) and not same_figure(current, entry) and self.figures.find_same(current) is None:
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Question)
            box.setWindowTitle("Current figure not saved")
            box.setText(f"The current figure is not saved. Load “{name}” anyway?")
            save = box.addButton("Save it first…", QMessageBox.AcceptRole)
            discard = box.addButton("Load without saving", QMessageBox.DestructiveRole)
            box.addButton(QMessageBox.Cancel)
            box.setDefaultButton(save)
            box.exec()
            if box.clickedButton() is save:
                if not self.save_figure_as():
                    return False
            elif box.clickedButton() is not discard:
                return False
        self.plot_setup.set_variables(variables_of(entry))
        self.detail.figure.apply_options(entry.get("options", {}))
        self.detail.setCurrentIndex(FIGURE)
        self._figure_name = name
        self.statusBar().showMessage(f"Loaded figure “{name}”", 6000)
        return True

    def manage_figures(self) -> None:
        from .widgets.figures_dialog import FiguresDialog

        start = str(self.datasets[0].path.parent) if self.datasets else ""
        FiguresDialog(self.figures, self.load_figure, start, self).exec()

    # ----------------------------------------------------------------- help
    def show_help(self, topic: str | None = None) -> None:
        from .widgets.help_window import HelpWindow

        if self.help_window is None:
            self.help_window = HelpWindow(self)
        self.help_window.show_topic(topic)

    def show_about(self) -> None:
        QMessageBox.about(
            self, "About NPY Viewer",
            f"<h3>NPY Viewer {__version__}</h3>"
            "<p>Browse NumPy .npy / .npz files, build figures from one or many files "
            "and export them as Python scripts.</p>"
            "<p>Press <b>F1</b> for the user guide.</p>",
        )

    # ------------------------------------------------------------- settings
    def _on_pickle_toggled(self, checked: bool) -> None:
        self.settings.allow_pickle = checked
        self.settings.save()
        self.reload()

    def open_settings(self) -> None:
        dlg = SettingsDialog(self.settings, self)
        if not dlg.exec():
            return
        old = self.settings
        self.settings = dlg.result_settings()
        self.settings.save()
        self.tree.max_children = self.settings.max_children
        self.detail.set_precision(self.settings.float_precision)
        self.evaluator.set_workers(self.settings.compute_threads)
        procpool.configure(self.settings.processes())
        self.act_pickle.blockSignals(True)
        self.act_pickle.setChecked(self.settings.allow_pickle)
        self.act_pickle.blockSignals(False)
        # reload only if something that affects loading or display changed
        if replace(self.settings, load_threads=old.load_threads, remember_plot=old.remember_plot,
                   compute_threads=old.compute_threads, compute_processes=old.compute_processes) != old:
            self.reload()

    # --------------------------------------------------------- drag & drop
    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        dropped = [Path(u.toLocalFile()) for u in event.mimeData().urls() if u.isLocalFile()]
        folders = [p for p in dropped if p.is_dir()]
        paths = [p for p in dropped if p.is_file()]
        if folders:
            paths += self._files_from_folders(folders)  # one question for all dropped folders
        if paths:
            self.open_files(paths, replace=False)  # dropping adds to the open files

    # -------------------------------------------------------- window state
    def _restore_window_state(self) -> None:
        qs = QSettings()
        if (geom := qs.value("window/geometry")) is not None:
            self.restoreGeometry(geom)
        if (split := qs.value("window/splitter")) is not None:
            self.splitter.restoreState(split)
        if (split := qs.value("window/left_splitter")) is not None:
            self.left_splitter.restoreState(split)

    def closeEvent(self, event) -> None:
        self._cancel_job()
        qs = QSettings()
        qs.setValue("window/geometry", self.saveGeometry())
        qs.setValue("window/splitter", self.splitter.saveState())
        qs.setValue("window/left_splitter", self.left_splitter.saveState())
        super().closeEvent(event)
