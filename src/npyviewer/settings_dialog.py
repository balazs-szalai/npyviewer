"""Settings dialog."""

import os
from dataclasses import replace

from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QHBoxLayout, QLineEdit,
    QPushButton, QSpinBox,
)

from .settings import Settings

ENCODINGS = ["ASCII", "latin1", "bytes"]


class SettingsDialog(QDialog):
    def __init__(self, settings: Settings, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self._settings = settings

        self.allow_pickle = QCheckBox("Allow loading pickled Python objects")
        self.allow_pickle.setToolTip(
            "Needed for files that contain dicts, lists or other Python objects.\n"
            "Unpickling can run arbitrary code - only use it for files you trust."
        )
        self.allow_pickle.setChecked(settings.allow_pickle)

        self.ask_on_pickle = QCheckBox("Ask me when a file needs pickle")
        self.ask_on_pickle.setChecked(settings.ask_on_pickle)

        self.mmap = QCheckBox("Memory-map plain arrays (faster for very large files)")
        self.mmap.setChecked(settings.mmap)

        self.encoding = QComboBox()
        self.encoding.addItems(ENCODINGS)
        self.encoding.setToolTip("Use 'latin1' for files pickled with Python 2.")
        self.encoding.setCurrentText(settings.encoding)

        self.max_children = QSpinBox()
        self.max_children.setRange(10, 1_000_000)
        self.max_children.setSingleStep(100)
        self.max_children.setValue(settings.max_children)

        self.precision = QSpinBox()
        self.precision.setRange(1, 17)
        self.precision.setValue(settings.float_precision)

        self.load_threads = QSpinBox()
        self.load_threads.setRange(1, 64)
        self.load_threads.setValue(settings.load_threads)
        self.load_threads.setSuffix(" files at a time")
        self.load_threads.setToolTip(
            "How many files are read at the same time. Much faster for many files on a\n"
            "network or ssh-mounted folder (try 16-32 there); 1 = one after another.")

        cores = os.cpu_count() or 1
        self.cores = QSpinBox()
        self.cores.setRange(0, 512)
        self.cores.setSpecialValueText(f"auto ({max(1, cores - 1)} of {cores})")
        self.cores.setValue(settings.cores)
        self.cores.setSuffix(" cores")
        self.cores.setToolTip(
            "How many cores compute the variables and load many files: as many threads and helper\n"
            "processes (for per-file Python work: fits, loops, user functions). The data is not copied\n"
            "to them: the stacked file data and results are in shared memory.\n"
            "auto = all cores but one (the window keeps one); 1 = no helper processes.")
        self.figure_processes = QSpinBox()
        self.figure_processes.setRange(1, 256)
        self.figure_processes.setValue(settings.figure_workers())
        self.figure_processes.setSuffix(" processes")
        self.figure_processes.setToolTip(
            "Processes with matplotlib - each needs a few hundred MB of memory, and they start only\n"
            "when needed: separate figures per group are drawn by this many in parallel, and images of\n"
            "big heatmaps / very many lines by this many helpers. Many plots: more; few plots of big\n"
            "data: fewer (leaves the memory to the data). Unused ones end after a few idle minutes.")

        self.remember_plot = QCheckBox("Remember the plot setup between sessions")
        self.remember_plot.setToolTip("Open another file with the same structure and get the same figure.")
        self.remember_plot.setChecked(settings.remember_plot)

        self.lazy_compute = QCheckBox("Compute only what the figure uses")
        self.lazy_compute.setToolTip(
            "Variables that are not drawn (and not needed by what is drawn, its heatmap y, split, only,\n"
            "Repeat per group or Lines) are not computed for all files - only for the selected file,\n"
            "for the Result column. Saves time and memory with many files.")
        self.lazy_compute.setChecked(settings.lazy_compute)
        self.keep_intermediates = QCheckBox("Keep intermediate results in memory")
        self.keep_intermediates.setToolTip(
            "Off (saves memory): results only used to compute other variables are dropped as soon as\n"
            "they are no longer needed, and computed again when something that uses them changes.\n"
            "On: they stay, so editing an expression further down is faster - but with many files\n"
            "they can need a lot of memory.")
        self.keep_intermediates.setChecked(settings.keep_intermediates)

        self.memory_limit = QDoubleSpinBox()
        self.memory_limit.setRange(0.0, 65536.0)
        self.memory_limit.setDecimals(1)
        self.memory_limit.setSingleStep(1.0)
        self.memory_limit.setSuffix(" GB")
        self.memory_limit.setSpecialValueText("no limit")
        self.memory_limit.setValue(settings.memory_limit_gb)
        self.memory_limit.setToolTip(
            "When the loaded data and results reach this size, further large arrays are kept in files\n"
            "in the spill folder (use a fast SSD) instead of in memory. They are used exactly like the\n"
            "others - the operating system keeps the parts in use in RAM and the rest in the file, so\n"
            "datasets larger than the memory can be opened and computed. Slower than RAM, but far\n"
            "better than Windows swapping. Counts the viewer's large arrays (approximately its memory).\n"
            "'no limit': everything in memory, as usual.")
        self.spill_folder = QLineEdit(settings.spill_folder)
        self.spill_folder.setPlaceholderText("the system's temporary folder")
        browse = QPushButton("…")
        browse.setFixedWidth(30)
        browse.clicked.connect(self._choose_spill_folder)
        spill_row = QHBoxLayout()
        spill_row.addWidget(self.spill_folder, 1)
        spill_row.addWidget(browse)

        self.remote_figures = QCheckBox("Draw figures in a separate process (takes effect after a restart)")
        self.remote_figures.setToolTip(
            "On: matplotlib builds and draws the figure in a process of its own - the window never waits\n"
            "for it, even for figures that take minutes; zoom, pan and the other tools work as usual.\n"
            "Also needed to draw a layout repeated per group as separate figures, in parallel.\n"
            "Off: drawn by the window itself (in a background thread).")
        self.remote_figures.setChecked(settings.remote_figures)

        self.script_progress = QCheckBox("Progress bars in Python scripts (npyviewer.open & co.)")
        self.script_progress.setToolTip(
            "Scripts that use NPY Viewer show progress bars while loading files, arranging stacks,\n"
            "computing variables and drawing figures. A script can override it: progress=False.")
        self.script_progress.setChecked(settings.script_progress)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        form = QFormLayout(self)
        form.addRow(self.allow_pickle)
        form.addRow(self.ask_on_pickle)
        form.addRow(self.mmap)
        form.addRow("Pickle encoding:", self.encoding)
        form.addRow("Max items per tree node:", self.max_children)
        form.addRow("Float precision (digits):", self.precision)
        form.addRow("Parallel file loading:", self.load_threads)
        form.addRow("Computing on:", self.cores)
        form.addRow("Figure processes:", self.figure_processes)
        form.addRow("Memory:", self.lazy_compute)
        form.addRow("", self.keep_intermediates)
        form.addRow("Memory limit:", self.memory_limit)
        form.addRow("Spill folder:", spill_row)
        form.addRow(self.remember_plot)
        form.addRow(self.remote_figures)
        form.addRow(self.script_progress)
        form.addRow(buttons)

    def _choose_spill_folder(self) -> None:
        from PySide6.QtWidgets import QFileDialog
        folder = QFileDialog.getExistingDirectory(self, "Folder for arrays beyond the memory limit (a fast SSD)",
                                                  self.spill_folder.text())
        if folder:
            self.spill_folder.setText(folder)

    def result_settings(self) -> Settings:
        return replace(
            self._settings,
            allow_pickle=self.allow_pickle.isChecked(),
            ask_on_pickle=self.ask_on_pickle.isChecked(),
            mmap=self.mmap.isChecked(),
            encoding=self.encoding.currentText(),
            max_children=self.max_children.value(),
            float_precision=self.precision.value(),
            remember_plot=self.remember_plot.isChecked(),
            load_threads=self.load_threads.value(),
            cores=self.cores.value(),
            figure_processes=self.figure_processes.value(),
            script_progress=self.script_progress.isChecked(),
            remote_figures=self.remote_figures.isChecked(),
            lazy_compute=self.lazy_compute.isChecked(),
            keep_intermediates=self.keep_intermediates.isChecked(),
            memory_limit_gb=self.memory_limit.value(),
            spill_folder=self.spill_folder.text().strip(),
        )
