"""Read-only checkpoint browser and opt-in model.py comparison."""

import json
from collections import Counter
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFontDatabase
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from . import checkpoint, packages
from .editor import button


class CheckpointInspector(QDialog):
    def __init__(self, window, selected=""):
        super().__init__(window)
        self.host = window
        self.setWindowTitle("Checkpoint Inspector")
        self.resize(1050, 680)
        box = QVBoxLayout(self)
        box.addWidget(
            QLabel(
                "Select a checkpoint or package config.json. Reading shapes does not run model.py."
            )
        )
        controls = QHBoxLayout()
        box.addLayout(controls)
        self.source = QLineEdit(selected)
        self.source.setPlaceholderText("Path to .ckpt, .pt, .pth or config.json")
        controls.addWidget(self.source, 1)
        button(controls, "Browse…", self.browse)
        button(controls, "Read checkpoint", self.read, True).setDefault(True)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.PlainText)
        self.summary.setTextInteractionFlags(Qt.TextSelectableByMouse)
        box.addWidget(self.summary)
        self.tabs = QTabWidget()
        box.addWidget(self.tabs, 1)
        page = QWidget()
        self.tabs.addTab(page, "Layers and buffers")
        layers = QVBoxLayout(page)
        filters = QHBoxLayout()
        layers.addLayout(filters)
        self.query = QLineEdit()
        self.query.setPlaceholderText("Filter by checkpoint or model layer name")
        self.only = QCheckBox("Differences only")
        filters.addWidget(self.query, 1)
        filters.addWidget(self.only)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(
            ["Model key", "Checkpoint shape", "model.py shape", "Dtype", "Status"]
        )
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setShowGrid(False)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        for col, width in enumerate((172, 160, 100, 152), 1):
            self.table.setColumnWidth(col, width)
        layers.addWidget(self.table)
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
        self.tabs.addTab(self.details, "Hyperparameters")
        actions = QHBoxLayout()
        box.addLayout(actions)
        self.compare_button = button(actions, "Compare with model.py…", self.compare)
        self.copy_button = button(actions, "Copy report", self.copy)
        actions.addStretch()
        button(actions, "Close", self.reject)
        self.query.textChanged.connect(self.filter)
        self.only.toggled.connect(self.filter)
        self.source.textChanged.connect(self.clear)
        self.clear()

    def clear(self):
        self.data = None
        self.table.setRowCount(0)
        self.details.clear()
        self.summary.setText(
            "Read a checkpoint to see its saved tensors and training settings."
        )
        self.only.setChecked(False)
        self.only.setEnabled(False)
        self.compare_button.setEnabled(False)
        self.copy_button.setEnabled(False)

    def browse(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Checkpoint or package",
            "",
            "Checkpoint or config (*.ckpt *.pt *.pth config.json)",
        )
        if path:
            self.source.setText(path)
            self.read()

    def read(self):
        if not self.source.text().strip():
            self.browse()
            return
        self.clear()
        path = Path(self.source.text().strip()).absolute()
        self.host.work(
            "Reading checkpoint metadata…",
            lambda _: checkpoint.read_checkpoint(path),
            self.display,
            owner=self,
        )

    def display(self, data):
        self.data = data
        rows = data["rows"]
        counts = Counter(r["status"] for r in rows)
        title = f"{data['filename']}    ·    {data['key']}    ·    {len(rows):,} tensors    ·    {data['elements']:,} values"
        if data["prefix"]:
            title += f"    ·    Removed prefix {data['prefix']}"
        if data["compared"]:
            status = "    ·    ".join(
                f"{counts[k]:,} {label}"
                for k, label in (
                    ("Match", "matched"),
                    ("Shape mismatch", "shape mismatches"),
                    ("Missing", "missing"),
                    ("Unexpected", "unexpected"),
                )
            )
        elif data["comparable"]:
            status = "Ready to compare names and shapes. Comparison constructs the architecture without applying weights."
        else:
            status = (
                data["warning"]
                or "For comparison, open a package with matching config.json, model.py and checkpoint."
            )
        self.summary.setText(title + "\n" + status)
        self.query.clear()
        self.only.setChecked(False)
        self.only.setEnabled(data["compared"])
        self.compare_button.setEnabled(data["comparable"] and not data["compared"])
        self.copy_button.setEnabled(True)
        self.table.setUpdatesEnabled(False)
        self.table.setRowCount(len(rows))
        for index, row in enumerate(rows):
            values = [
                row[k] for k in ("name", "checkpoint", "model", "dtype", "status")
            ]
            for col, value in enumerate(values):
                item = QTableWidgetItem("—" if value is None else str(value))
                item.setToolTip(
                    item.text()
                    if col or not row["original"]
                    else f"Original key: {row['original']}"
                )
                if col == 4:
                    color = {"Match": "#49e6a8", "Unchecked": "#a5b8cd"}.get(
                        value, "#ffb84a"
                    )
                    item.setForeground(QColor(color))
                self.table.setItem(index, col, item)
            self.table.setRowHidden(index, False)
        self.table.setUpdatesEnabled(True)
        info = data["metadata"]
        text = json.dumps(info, indent=2, ensure_ascii=False) if info else ""
        if not {"hyper_parameters", "hparams", "hyperparameters"}.intersection(info):
            text = "No training hyperparameters saved in this checkpoint.\n" + text
        if data["architecture"] is not None:
            text += "\n\nPackage architecture (config.json)\n" + json.dumps(
                data["architecture"], indent=2, ensure_ascii=False
            )
        self.details.setPlainText(text)
        self.tabs.setCurrentIndex(0)
        self.only.setChecked(bool(data["compared"] and counts["Match"] != len(rows)))

    def filter(self):
        if self.data:
            term = self.query.text().casefold()
            for i, row in enumerate(self.data["rows"]):
                hide = (self.only.isChecked() and row["status"] == "Match") or (
                    term not in row["name"].casefold()
                    and term not in (row["original"] or "").casefold()
                )
                self.table.setRowHidden(i, hide)

    def copy(self):
        QApplication.clipboard().setText(
            json.dumps(self.data, indent=2, ensure_ascii=False)
        )

    def compare(self):
        source = Path(self.source.text().strip()).absolute()
        mode = self.data["mode"]
        home = self.host.home
        filename = self.data["filename"]

        def prepare(_):
            path, cfg = checkpoint.resolve(source)
            if path.name != filename or not cfg:
                raise ValueError("The selected checkpoint changed. Read it again.")
            return packages.snapshot(home, mode, path.parent)

        def authorize(root):
            prompt = QMessageBox(self)
            prompt.setWindowTitle("Trust model.py for comparison?")
            prompt.setTextFormat(Qt.PlainText)
            prompt.setText(
                f"Run the architecture factory from {source}?\n\nSHA-256 package ID\n{root.parent.name}\n\n"
                "Only trust code and helpers you have reviewed. They run with your account permissions. "
                "The inspector compares state dictionaries without loading weights into the model or approving it."
            )
            prompt.setStandardButtons(QMessageBox.Yes | QMessageBox.Cancel)
            prompt.setDefaultButton(QMessageBox.Cancel)
            if prompt.exec() == QMessageBox.Yes:
                self.host.work(
                    "Comparing layer shapes…",
                    lambda _: checkpoint.compare_snapshot(home, mode, root),
                    self.display,
                    owner=self,
                )

        self.host.work("Verifying package files…", prepare, authorize, owner=self)
