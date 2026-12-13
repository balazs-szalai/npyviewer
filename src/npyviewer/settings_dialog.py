"""Settings dialog."""

import os
from dataclasses import replace

from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QSpinBox,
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
        self.compute_threads = QSpinBox()
        self.compute_threads.setRange(0, 256)
        self.compute_threads.setSpecialValueText(f"auto (all {cores} cores)")
        self.compute_threads.setValue(settings.compute_threads)
        self.compute_threads.setSuffix(" threads")
        self.compute_threads.setToolTip(
            "How many threads compute the plot variables (files and independent expressions\n"
            "in parallel). 0 = one per CPU core.")

        self.compute_processes = QSpinBox()
        self.compute_processes.setRange(-1, 256)
        self.compute_processes.setSpecialValueText(f"auto ({max(0, cores - 1)})")
        self.compute_processes.setValue(settings.compute_processes)
        self.compute_processes.setSuffix(" helper processes")
        self.compute_processes.setToolTip(
            "Separate Python processes for work that threads cannot share: expressions computed\n"
            "file by file (fits, loops, user functions without @elementwise/@rowwise).\n"
            "Data is not copied to them: the stacked file data and results are in shared memory.\n"
            "auto = one per CPU core except one; 0 = threads only.")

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
        form.addRow("Parallel computing:", self.compute_threads)
        form.addRow("Per-file Python work:", self.compute_processes)
        form.addRow("Memory:", self.lazy_compute)
        form.addRow("", self.keep_intermediates)
        form.addRow(self.remember_plot)
        form.addRow(self.script_progress)
        form.addRow(buttons)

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
            compute_threads=self.compute_threads.value(),
            compute_processes=self.compute_processes.value(),
            script_progress=self.script_progress.isChecked(),
            lazy_compute=self.lazy_compute.isChecked(),
            keep_intermediates=self.keep_intermediates.isChecked(),
        )
