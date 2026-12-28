import sys
import traceback
from pathlib import Path

from PySide6.QtCore import Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QImageReader, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressDialog,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from . import inference
from . import storage as db
from .editor import Editor, button


class Task(QThread):
    report = Signal(str)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn
        self.error = None

    def run(self):
        try:
            self.result = self.fn(self.report.emit)
        except Exception as ex:
            traceback.print_exc()
            self.error = str(ex) or type(ex).__name__


class NewProject(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.setWindowTitle("New project")
        self.setMinimumWidth(660)
        form = QFormLayout(self)
        form.setSpacing(18)
        self.name = QLineEdit()
        form.addRow("Project name", self.name)
        browse = QHBoxLayout()
        self.source = QLineEdit()
        browse.addWidget(self.source)
        button(browse, "Browse…", self.browse)
        form.addRow("Image folder", browse)
        form.addRow(
            QLabel("JPG and PNG files will be copied to local project storage.")
        )
        self.available = window.available
        self.home = window.home
        self.mode = QComboBox()
        self.mode.addItems(["Manual", "Panel only", "Semantic", "Instance"])
        form.addRow("Annotation mode", self.mode)
        self.sam = QComboBox()
        self.hole = QComboBox()
        for size in window.sizes:
            for family, path in self.available:
                if family == "Panel/SAM/" + size:
                    self.sam.addItem(f"{size} · {self.label(path)}", [size, str(path)])
        form.addRow("Panel model", self.sam)
        form.addRow("Hole model", self.hole)
        self.threshold = QDoubleSpinBox()
        self.threshold.setRange(0.01, 0.99)
        self.threshold.setSingleStep(0.05)
        self.threshold.setValue(0.5)
        form.addRow("Project threshold", self.threshold)
        self.mode.currentTextChanged.connect(self.update_mode)
        self.update_mode(self.mode.currentText())
        form.addRow(QLabel(window.hw))
        form.addRow(
            QLabel(
                "Connected"
                if window.common
                else "Offline · name will be checked on transfer"
            )
        )
        bottom = QHBoxLayout()
        bottom.addStretch()
        button(bottom, "Cancel", self.reject)
        button(bottom, "Create && start", self.confirm, True)
        form.addRow(bottom)

    def label(self, path):
        local = path.is_relative_to(self.home)
        rel = str(path).split("Models")[-1]
        return ("Local" if local else "Common") + " · " + rel[-36:]

    def update_mode(self, mode):
        self.hole.clear()
        for family, path in self.available:
            if family in (
                "Holes/Semantic/UNet",
                "Holes/Instance/MaskRCNN",
            ) and family.startswith("Holes/" + mode):
                self.hole.addItem(
                    f"{family.split('/')[-1]} · {self.label(path)}", str(path)
                )
        self.sam.setEnabled(mode != "Manual")
        for w in (self.hole, self.threshold):
            w.setEnabled(mode in ("Semantic", "Instance"))

    def browse(self):
        path = QFileDialog.getExistingDirectory(self, "Select one image folder")
        if path:
            self.source.setText(path)

    def confirm(self):
        mode = self.mode.currentText()
        if not self.source.text().strip() or not self.name.text().strip():
            return QMessageBox.warning(
                self, "Missing fields", "Enter a project name and source folder."
            )
        if (mode != "Manual" and not self.sam.count()) or (
            self.hole.isEnabled() and not self.hole.count()
        ):
            return QMessageBox.warning(
                self,
                "Models unavailable",
                "Check AI packages and model folders, or use Manual.",
            )
        self.opts = dict(
            mode=mode,
            sam=self.sam.currentData(),
            model=self.hole.currentData(),
            threshold=self.threshold.value(),
        )
        self.accept()


class Window(QMainWindow):
    def __init__(self, home=db.HOME):
        super().__init__()
        self.home = home
        self.config = home / "connection.json"
        self.common = None
        self.available = []
        self.hw = "Checking hardware…"
        self.sizes = []
        self.task = None
        self.setWindowTitle("Panel Annotator")
        self.resize(1360, 820)
        self.manager()
        QTimer.singleShot(0, self.refresh)

    def work(self, title, fn, done, failed=None):
        if self.task:
            return
        self.busy = QProgressDialog(title, "", 0, 0, self)
        self.busy.setCancelButton(None)
        self.busy.setWindowTitle("Panel Annotator")
        self.busy.setWindowModality(Qt.ApplicationModal)
        self.busy.setMinimumWidth(440)
        self.busy.show()
        self.centralWidget().setEnabled(False)
        task = self.task = Task(fn)
        task.report.connect(self.busy.setLabelText)

        def stop():
            self.busy.close()
            self.busy.deleteLater()
            self.centralWidget().setEnabled(True)
            self.task = None
            task.deleteLater()
            self.last_error = task.error
            if task.error:
                QMessageBox.warning(self, title, task.error[:1200])
                if failed:
                    failed()
            else:
                done(task.result)

        task.finished.connect(stop)
        task.start()

    def closeEvent(self, e):
        if self.task:
            e.ignore()
        elif isinstance(self.centralWidget(), Editor):
            self.centralWidget().remember()
            self.centralWidget().save()

    def manager(self):
        page = QWidget()
        self.setCentralWidget(page)
        box = QVBoxLayout(page)
        box.setContentsMargins(36, 32, 36, 24)
        box.setSpacing(20)
        head = QHBoxLayout()
        box.addLayout(head)
        head.addWidget(QLabel("<h1>Local projects</h1>Projects stored on this PC"))
        head.addStretch()
        button(head, "Common folder…", self.choose)
        button(head, "Models", self.catalog)
        button(head, "Refresh", self.refresh)
        button(head, "＋ New project", self.new, True)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search projects")
        self.search.textChanged.connect(self.filter)
        box.addWidget(self.search)
        row = QHBoxLayout()
        box.addLayout(row, 1)
        self.table = t = QTableWidget(0, 4)
        t.setHorizontalHeaderLabels(["Project", "Status", "Approved", "Created"])
        t.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        t.horizontalHeader().setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        t.verticalHeader().hide()
        t.verticalHeader().setDefaultSectionSize(54)
        t.setShowGrid(False)
        t.setSelectionBehavior(QTableWidget.SelectRows)
        t.setSelectionMode(QTableWidget.SingleSelection)
        t.setEditTriggers(QTableWidget.NoEditTriggers)
        row.addWidget(t, 1)
        inspector = QVBoxLayout()
        row.addLayout(inspector)
        self.preview = QLabel()
        self.preview.setFixedSize(300, 345)
        self.preview.setAlignment(Qt.AlignCenter)
        inspector.addWidget(self.preview)
        self.summary = QLabel()
        self.summary.setTextFormat(Qt.PlainText)
        inspector.addWidget(self.summary)
        self.resume = button(inspector, "Open project", self.open_selected, True)
        inspector.addStretch()
        self.import_button = button(
            inspector, "Import VIA 2 JSON…", self.import_annotations
        )
        self.connection = QLabel()
        self.connection.setTextFormat(Qt.PlainText)
        box.addWidget(self.connection)
        self.entries = []
        for path in sorted(
            (self.home / "Projects").glob("*/project.json"), reverse=True
        ):
            try:
                p = db.read(path)
                count = sum(im["approved"] for im in p["images"])
                values = [
                    p["name"],
                    p["status"],
                    f"{count} / {len(p['images'])}",
                    p["created"][:10],
                ]
            except (OSError, ValueError, KeyError) as ex:
                QMessageBox.warning(self, "Cannot open project", f"{path}: {ex}")
                continue
            i = t.rowCount()
            t.insertRow(i)
            for col, v in enumerate(values):
                t.setItem(i, col, QTableWidgetItem(v))
            self.entries.append((path.parent, p))
        t.currentCellChanged.connect(self.select)
        t.cellDoubleClicked.connect(self.open_selected)
        if self.entries:
            t.selectRow(0)
        else:
            self.resume.hide()
            self.import_button.hide()
            self.summary.setText(
                "Choose a common folder or\ncreate a local project offline."
            )
        self.status()

    def filter(self, text):
        for i, (_, p) in enumerate(self.entries):
            self.table.setRowHidden(i, text.casefold() not in p["name"].casefold())

    def select(self, i, *args):
        if i < 0:
            return
        folder, p = self.entries[i]
        r = QImageReader(str(folder / "images" / p["images"][p["index"]]["filename"]))
        r.setScaledSize(r.size().scaled(self.preview.size(), Qt.KeepAspectRatio))
        self.preview.setPixmap(QPixmap.fromImage(r.read()))
        self.summary.setText(
            p["name"]
            + "\n"
            + p["options"]["mode"]
            + "  ·  "
            + self.table.item(i, 2).text()
            + " approved"
        )
        self.resume.setText(
            "Reopen project" if p["status"] == "Completed" else "Resume review  →"
        )

    def import_annotations(self):
        i = self.table.currentRow()
        if i < 0 or self.table.isRowHidden(i):
            return
        folder, p = self.entries[i]
        if p["options"]["mode"] != "Manual":
            return QMessageBox.information(
                self, "Import", "Select an empty manual project."
            )
        filename, _ = QFileDialog.getOpenFileName(
            self, "VIA 2 annotations", "", "JSON (*.json)"
        )
        if not filename:
            return
        if (
            QMessageBox.question(
                self,
                "Legacy categories",
                "For numeric labels, treat 3 as panel and 1 or 2 as hole? Rectangles become polygons.",
            )
            != QMessageBox.Yes
        ):
            return
        try:
            count = db.import_via(db.read(Path(filename)), p)
            db.dump(folder / "project.json", p)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as ex:
            return QMessageBox.warning(self, "Import failed", str(ex))
        QMessageBox.information(
            self, "Import complete", f"{count} matching images imported for review."
        )
        self.editor(folder)

    def open_selected(self, *args):
        i = self.table.currentRow()
        if i >= 0 and not self.table.isRowHidden(i):
            self.editor(self.entries[i][0])

    def status(self):
        self.connection.setText(
            (
                f"Connected · {self.common}"
                if self.common
                else "Offline · Use Common folder… to connect"
            )
            + "    |    "
            + str(len(self.available))
            + " checkpoints found    |    "
            + self.hw
        )

    def choose(self):
        root = QFileDialog.getExistingDirectory(
            self, "Choose or create the common folder"
        )
        if root:
            self.refresh(Path(root))

    def refresh(self, selected=None):
        def scan(report):
            local = list(db.models(self.home))
            info = inference.hardware()
            try:
                root = selected or (
                    Path(db.read(self.config)["root"]) if self.config.exists() else None
                )
                if root:
                    if root.resolve().is_relative_to(
                        self.home.resolve()
                    ) or self.home.resolve().is_relative_to(root.resolve()):
                        raise ValueError(
                            "Keep the common folder separate from local app data."
                        )
                    shared = db.setup(root)
                    if selected:
                        db.dump(self.config, {"root": str(root)})
                    return info, root, shared + local, None
            except (OSError, KeyError, ValueError) as ex:
                return info, None, local, str(ex)
            return info, None, local, None

        def finish(data):
            (self.hw, self.sizes), self.common, self.available, err = data
            self.status()
            if err:
                QMessageBox.warning(
                    self, "Offline", err + "\nLocal projects remain available."
                )
            elif selected:
                self.catalog()

        self.work("Checking hardware and folders…", scan, finish)

    def catalog(self):
        d = QDialog(self)
        d.setWindowTitle("Model folders")
        box = QVBoxLayout(d)
        box.addWidget(
            QLabel(
                "Drop trusted .pth / .pt weights into Models, then refresh. Compatibility is checked at load."
            )
        )
        for family in db.FAMILIES:
            n = sum(f == family for f, p in self.available)
            state = (
                "Discovery only"
                if family.endswith(("StarDist", "SegFormer"))
                else "Detected"
            )
            button(
                box,
                f"{family}     ·     {state}   {n}",
                lambda f=family: QDesktopServices.openUrl(
                    QUrl.fromLocalFile(str((self.common or self.home) / "Models" / f))
                ),
            )

        def local():
            family, ok = QInputDialog.getItem(
                d, "Import locally", "Architecture", db.FAMILIES, 0, False
            )
            if ok:
                path, _ = QFileDialog.getOpenFileName(
                    d, "Trusted state dictionary", "", "Weights (*.pth *.pt)"
                )
                if path:
                    d.accept()
                    self.work(
                        "Importing checkpoint…",
                        lambda _: db.import_model(Path(path), family, self.home),
                        lambda _: self.refresh(),
                    )

        button(box, "Import local checkpoint…", local)
        button(box, "Close", d.accept, True)
        d.exec()

    def new(self):
        d = NewProject(self)
        if d.exec():
            name, src = d.name.text(), Path(d.source.text())
            opts = d.opts
            self.work(
                "Copying images and reserving project…",
                lambda _: db.create(self.home, self.common, name, src, opts),
                lambda folder: self.editor(folder, d.opts["mode"] != "Manual"),
            )

    def editor(self, folder, start=False):
        p = db.read(folder / "project.json")

        def process():
            def go(report):
                try:
                    return inference.run(folder, p, report)
                except RuntimeError as ex:
                    if "out of memory" not in str(ex).lower():
                        raise
                report("GPU memory exhausted · retrying on CPU")
                return inference.run(folder, p, report, "cpu")

            def loaded(msg):
                if msg:
                    QMessageBox.information(self, "Panel review", msg)
                self.editor(folder)

            self.work(
                "Loading trusted models…", go, loaded, lambda: self.editor(folder)
            )

        if start:
            return process()
        ed = Editor(folder, p)
        self.setCentralWidget(ed)
        ed.back.connect(self.manager)
        ed.process.connect(process)

        def finish():
            p["status"] = "Pending transfer"
            ed.save()
            if not self.common:
                QMessageBox.information(
                    self,
                    "Pending transfer",
                    "Connect the common folder, reopen and finish to retry.",
                )
                return self.manager()

            def ok(_):
                p["status"] = "Completed"
                ed.save()
                self.manager()

            def retry():
                if "already reserved" in self.last_error:
                    name, ok = QInputDialog.getText(
                        self, "Name conflict", "New common project name"
                    )
                    if ok:
                        p["shared_name"] = name
                        return finish()
                self.manager()

            self.work(
                "Transferring and verifying…",
                lambda _: db.publish(folder, self.common, p),
                ok,
                retry,
            )

        ed.finish.connect(finish)
        QTimer.singleShot(0, ed.restore)


def main():
    app = QApplication(sys.argv)
    QImageReader.setAllocationLimit(1024)
    app.setStyle("Fusion")
    app.setStyleSheet((Path(__file__).parent / "theme.qss").read_text())
    win = Window()
    win.showMaximized()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
