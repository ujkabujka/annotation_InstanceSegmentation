"""Package authoring and explicit authorization from the model catalog."""

import json
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QTabWidget,
    QVBoxLayout,
)

from . import packages
from .editor import button


class CreatePackage(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.setWindowTitle("Create Model Package")
        self.resize(790, 670)
        box = QVBoxLayout(self)
        form = QFormLayout()
        box.addLayout(form)
        self.name = QLineEdit()
        form.addRow("Package name", self.name)
        self.mode = QComboBox()
        self.mode.addItems(list(packages.MODES))
        form.addRow("Hole detection", self.mode)
        self.destination = QComboBox()
        if window.common:
            self.destination.addItem(f"Common · {window.common}", str(window.common))
        self.destination.addItem(f"Local · {window.home}", str(window.home))
        form.addRow("Save to", self.destination)
        self.weight = QLineEdit()
        self.helpers = QLineEdit()
        for label, field, fn in [
            ("Model file", self.weight, self.browse),
            ("Helper folder", self.helpers, self.folder),
        ]:
            row = QHBoxLayout()
            row.addWidget(field)
            browse = button(row, "Browse…", fn)
            if field is self.helpers:
                self.helper_button = browse
            form.addRow(label, row)
        self.helpers.setPlaceholderText(
            "Optional · copies Python and JSON files recursively"
        )
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        box.addWidget(self.hint)
        self.tabs = tabs = QTabWidget()
        self.script = QPlainTextEdit()
        self.script.setPlaceholderText("def build_model(config):\n    ...")
        self.settings = QPlainTextEdit(
            json.dumps(
                {
                    "architecture": {
                        "script": "model.py",
                        "factory": "build_model",
                        "parameters": {},
                    },
                    "checkpoint": {"state_dict_key": "auto", "remove_prefix": ""},
                    "input": {
                        "size": [512, 512],
                        "color_space": "RGB",
                        "scale": 255.0,
                        "mean": [0, 0, 0],
                        "std": [1, 1, 1],
                    },
                    "output": {"activation": "auto", "resize": False},
                },
                indent=2,
            )
        )
        for label, edit in [
            ("model.py", self.script),
            ("Parameters and normalization · JSON", self.settings),
        ]:
            edit.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
            tabs.addTab(edit, label)
        self.graph_settings = {}
        for mode, output in [
            ("Semantic", {"activation": "auto", "resize": False}),
            ("Instance", {"scores": "scores", "masks": "masks"}),
        ]:
            cfg = {
                "input": json.loads(self.settings.toPlainText())["input"],
                "output": output,
            }
            edit = QPlainTextEdit(json.dumps(cfg, indent=2))
            edit.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
            self.graph_settings[mode] = edit
            tabs.addTab(edit, "ONNX · " + mode + " settings")
        box.addWidget(tabs, 1)
        row = QHBoxLayout()
        box.addLayout(row)
        self.load_button = button(row, "Load model.py…", self.load)
        row.addStretch()
        button(row, "Cancel", self.reject)
        button(row, "Create package", self.confirm, True)

        self.weight.textChanged.connect(self.update_format)
        self.mode.currentTextChanged.connect(self.update_format)
        self.update_format()

    def update_format(self, *_):
        self.onnx = Path(self.weight.text().strip()).suffix.lower() == ".onnx"
        self.helpers.setEnabled(not self.onnx)
        self.helper_button.setEnabled(not self.onnx)
        self.load_button.setVisible(not self.onnx)
        self.hint.setText(
            "ONNX · Single float32 RGB input [1, 3, 512, 512]. Check normalization and output settings."
            if self.onnx
            else "Select an ONNX file or paste Python for PyTorch. Review all helpers before sharing."
        )
        if self.mode.currentText() == "Semantic":
            self.hint.setText(
                self.hint.text()
                + "\nAuto uses sigmoid for one logit or channel 1 for background/hole probabilities. Choose softmax for two logits."
            )
        for index in range(self.tabs.count()):
            visible = (
                (index == 2 + self.mode.currentIndex()) if self.onnx else index < 2
            )
            self.tabs.setTabVisible(index, visible)

    def browse(self):
        name, _ = QFileDialog.getOpenFileName(
            self, "Select model", "", "Models (*.onnx *.ckpt *.pth *.pt)"
        )
        if name:
            self.weight.setText(name)

    def folder(self):
        name = QFileDialog.getExistingDirectory(
            self, "Select a dedicated model source directory"
        )
        if name:
            self.helpers.setText(name)

    def load(self):
        name, _ = QFileDialog.getOpenFileName(
            self, "Select script", "", "Python (*.py)"
        )
        if name:
            try:
                self.script.setPlainText(Path(name).read_text(encoding="utf-8-sig"))
            except (ValueError, OSError) as exc:
                QMessageBox.warning(self, "Cannot read model.py", str(exc))

    def confirm(self):
        try:
            mode = self.mode.currentText()
            editor = self.graph_settings[mode] if self.onnx else self.settings
            settings = json.loads(editor.toPlainText())
            required = (
                ("input", "output") if self.onnx else ("architecture", "checkpoint")
            )
            if not isinstance(settings, dict) or not all(
                isinstance(settings.get(key), dict) for key in required
            ):
                raise ValueError(
                    f"Settings need {required[0]} and {required[1]} objects."
                )
            if not self.name.text().strip() or not self.weight.text().strip():
                raise ValueError("Enter a package name and select a model file.")
            script = ""
            helpers = None
            if not self.onnx:
                script = self.script.toPlainText()
                if not script.strip():
                    raise ValueError("Paste or load the PyTorch architecture.")
                compile(script, "model.py", "exec")
                if self.helpers.text().strip():
                    helpers = Path(self.helpers.text())
            self.args = (
                Path(self.destination.currentData()),
                mode,
                self.name.text().strip(),
                script,
                Path(self.weight.text().strip()),
                settings,
                helpers,
            )
        except (ValueError, SyntaxError) as exc:
            QMessageBox.warning(self, "Check package", str(exc))
            return
        self.accept()


class ConvertPackage(QDialog):
    def __init__(self, window, selected):
        super().__init__(window)
        self.setWindowTitle("Convert to ONNX")
        self.setMinimumWidth(720)
        box = QVBoxLayout(self)
        intro = QLabel(
            "Select the package folder containing config.json, model.py and the checkpoint. "
            "Conversion creates a separate ONNX package and keeps the original files."
        )
        intro.setWordWrap(True)
        box.addWidget(intro)
        form = QFormLayout()
        box.addLayout(form)
        row = QHBoxLayout()
        self.source = QLineEdit()
        self.source.setPlaceholderText("PyTorch package folder")
        row.addWidget(self.source, 1)
        button(row, "Browse…", self.browse)
        form.addRow("Source folder", row)
        self.name = QLineEdit()
        form.addRow("New package name", self.name)
        self.source.textChanged.connect(self.suggest_name)
        if selected:
            self.source.setText(selected)
        self.destination = QComboBox()
        self.destination.addItem(f"Local · {window.home}", str(window.home))
        if window.common:
            self.destination.addItem(f"Common · {window.common}", str(window.common))
        form.addRow("Save to", self.destination)
        tip = QLabel(
            "Requires PyTorch and Install-ONNX.cmd export. The app compares both models "
            "on three 512 × 512 RGB tiles using the CPU before saving."
        )
        tip.setWordWrap(True)
        box.addWidget(tip)
        actions = QHBoxLayout()
        box.addLayout(actions)
        actions.addStretch()
        button(actions, "Cancel", self.reject)
        button(actions, "Review conversion", self.confirm, True).setDefault(True)

    def browse(self):
        path = QFileDialog.getExistingDirectory(self, "Choose PyTorch package folder")
        if path:
            self.source.setText(path)

    def suggest_name(self, source):
        self.source.setToolTip(source)
        if not self.name.isModified():
            self.name.setText(
                Path(source.strip()).name[:95] + "_ONNX" if source.strip() else ""
            )

    def confirm(self):
        if not self.source.text().strip() or not self.name.text().strip():
            QMessageBox.warning(
                self,
                "Check conversion",
                "Choose a source folder and a new package name.",
            )
            return
        self.args = (
            Path(self.source.text().strip()),
            Path(self.destination.currentData()),
            self.name.text().strip(),
        )
        self.accept()


def convert_package(window, dialog, selected):
    form = ConvertPackage(window, selected)

    def submit():
        if not form.exec():
            return
        dialog.accept()
        source, target, name = form.args

        def authorize(info):
            mode, root, dest = info
            prompt = QMessageBox(window)
            prompt.setWindowTitle("Trust and convert model?")
            prompt.setTextFormat(Qt.PlainText)
            prompt.setText(
                f"Run Python from {source} to convert this {mode.lower()} model?\n\n"
                f"SHA-256 package ID\n{root.parent.name}\n\nSave to\n{dest}\n\n"
                "The worker has your Windows account permissions. Only continue if you trust "
                "model.py and every helper. Conversion does not approve either package."
            )
            prompt.setStandardButtons(QMessageBox.Yes | QMessageBox.Cancel)
            prompt.setDefaultButton(QMessageBox.Cancel)
            if prompt.exec() != QMessageBox.Yes:
                return

            def converted(path):
                QMessageBox.information(
                    window,
                    "ONNX package created",
                    f"PyTorch and ONNX matched on three test tiles.\n{path}\n\n"
                    f"Open Models, select {path.name} and choose Test Model to enable it. "
                    "Verify predictions on real images before using the whole project.",
                )
                window.refresh()

            window.work(
                "Converting to ONNX…",
                lambda report: packages.convert(
                    window.home, mode, root, target, name, report
                ),
                converted,
                submit,
            )

        window.work(
            "Verifying PyTorch package…",
            lambda _: packages.prepare_conversion(window.home, source, target, name),
            authorize,
            submit,
        )

    submit()


def package_controls(window, dialog, box):
    box.addWidget(
        QLabel("Custom packages · Test a version before using it for annotation")
    )
    choices = QComboBox()
    for label, root in [("Common", window.common), ("Local", window.home)]:
        if root:
            for mode, path in packages.discover(root):
                choices.addItem(f"{mode} · {label} · {path.name}", [mode, str(path)])
    if not choices.count():
        choices.setPlaceholderText("No packages found")
    box.addWidget(choices)
    row = QHBoxLayout()
    box.addLayout(row)

    def create():
        form = CreatePackage(window)

        def submit():
            if not form.exec():
                return
            dialog.accept()
            args = form.args

            def created(path):
                QMessageBox.information(
                    window,
                    "Package created",
                    f"{path}\nOpen Models and choose Test Model to enable this version.",
                )
                window.refresh()

            window.work(
                "Creating package…", lambda _: packages.create(*args), created, submit
            )

        submit()

    def test():
        mode, path = choices.currentData()
        dialog.accept()

        def prepare(_):
            root = packages.snapshot(window.home, mode, Path(path))
            return root, json.loads(
                (root / "config.json").read_text(encoding="utf8")
            ).get("framework") == "onnx"

        def authorize(info):
            root, onnx = info
            confirm = QMessageBox(window)
            confirm.setWindowTitle("Trust and load model?")
            confirm.setTextFormat(Qt.PlainText)
            question = "Test the ONNX graph" if onnx else "Run Python"
            warning = (
                "Use only trusted ONNX files. No model.py is loaded."
                if onnx
                else "The worker has your Windows account permissions. Only continue if you trust the script and every helper."
            )
            confirm.setText(
                f"{question} from {path}?\n\nSHA-256 package ID\n{root.parent.name}\n\n{warning} A successful test enables this local version."
            )
            confirm.setStandardButtons(QMessageBox.Yes | QMessageBox.Cancel)
            confirm.setDefaultButton(QMessageBox.Cancel)
            if confirm.exec() != QMessageBox.Yes:
                return

            def check(report):
                try:
                    return packages.test_model(window.home, mode, root)
                except RuntimeError as exc:
                    if "out of memory" not in str(exc).lower():
                        raise
                    report("Retrying on CPU…")
                    return packages.test_model(window.home, mode, root, "cpu")

            def passed(device):
                QMessageBox.information(
                    window,
                    "Model test passed",
                    f"{root.name} · {device.upper()} · 512 × 512\nAvailable in New project and Find holes.",
                )
                window.refresh()

            window.work("Model compatibility test", check, passed)

        window.work(
            "Verifying package files…",
            prepare,
            authorize,
        )

    def convert():
        selected = choices.currentData()
        convert_package(window, dialog, selected[1] if selected else "")

    def inspect():
        from .inspector import CheckpointInspector

        selected = choices.currentData()
        source = str(Path(selected[1]) / "config.json") if selected else ""
        CheckpointInspector(window, source).exec()

    button(row, "Create Model Package…", create)
    button(row, "Checkpoint Inspector…", inspect)
    button(row, "Convert to ONNX…", convert)
    button(row, "Test Model", test, True).setEnabled(choices.count() > 0)
