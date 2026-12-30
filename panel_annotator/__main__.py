import shutil
import sys
from html import escape
from pathlib import Path

from PySide6.QtCore import QLockFile, Qt, QTimer, QUrl, Slot
from PySide6.QtGui import QDesktopServices, QImageReader, QPixmap, QTransform
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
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
    QProgressBar,
    QProgressDialog,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from . import inference, packages
from . import storage as db
from .editor import Editor, button
from .package_dialog import package_controls
from .panel_dialog import PanelDialog
from .refinement import start_session
from .task import Task
from .tile_view import TilePreview


class InferenceDialog(QDialog):
    def __init__(self, parent, title, control):
        super().__init__(parent)
        self.control = control
        layout = QVBoxLayout(self)
        self.message = QLabel(title)
        layout.addWidget(self.message)
        self.preview = TilePreview()
        self.preview.hide()
        layout.addWidget(self.preview, 1)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        layout.addWidget(self.progress)
        actions = QHBoxLayout()
        layout.addLayout(actions)
        self.pause_button = button(actions, "Pause", self.toggle)
        self.stop_button = button(actions, "Stop", self.reject)

    @Slot(object)
    def show_plan(self, plan):
        self.preview.set_plan(plan)
        self.progress.setRange(0, len(plan.rectangles) if plan else 0)
        self.progress.setValue(0)
        if plan and self.preview.isHidden():
            self.preview.show()
            available = self.screen().availableGeometry()
            self.resize(
                min(780, available.width() - 60), min(720, available.height() - 100)
            )
            self.move(available.center() - self.rect().center())

    @Slot(int, bool)
    def tile_status(self, done, active):
        self.preview.set_status(done, active)
        self.progress.setValue(done)
        if (
            not active
            and not self.control.active.is_set()
            and not self.control.stopped.is_set()
        ):
            self.message.setText("Paused at tile boundary")

    @Slot(str)
    def setLabelText(self, text):
        if self.control.active.is_set() and not self.control.stopped.is_set():
            self.message.setText(text)

    def toggle(self):
        if self.control.active.is_set():
            self.control.active.clear()
            self.pause_button.setText("Resume")
            self.message.setText("Pausing at the next image or tile boundary…")
        else:
            self.control.active.set()
            self.pause_button.setText("Pause")
            self.message.setText("Resuming…")

    def reject(self):
        self.control.stop()
        self.message.setText("Stopping after the current operation…")
        self.pause_button.setEnabled(False)
        self.stop_button.setEnabled(False)


def sam_choices(window):
    # Rank by memory budget but allow an explicit override.
    for size in dict.fromkeys([*window.sizes, "vit_b", "vit_l", "vit_h"]):
        for family, path in window.available:
            if family == "Panel/SAM/" + size:
                warning = "" if size in window.sizes else " (check memory)"
                yield f"{size}{warning}", [size, str(path)]


def model_label(home, path):
    if path.name == "config.json":
        return f"Tested · {path.parent.name} · {path.parent.parent.name[:8]}"
    source = "Local" if path.is_relative_to(home) else "Common"
    return f"{source} · {path.name}"


class RunModel(QDialog):
    def __init__(self, window, stage, project):
        super().__init__(window)
        self.panel = stage in ("panel", "refine")
        self.setWindowTitle("Run SAM" if self.panel else "Find holes")
        self.setMinimumWidth(560)
        form = QFormLayout(self)
        form.setSpacing(14)
        self.model = QComboBox()
        if self.panel:
            for label, sam in sam_choices(window):
                self.model.addItem(
                    f"{label} · {model_label(window.home, Path(sam[1]))}",
                    dict(mode="Panel only", sam=sam),
                )
        else:
            for family, path in window.available:
                mode = {
                    "Holes/Semantic/UNet": "Semantic",
                    "Holes/Semantic/Custom": "Semantic",
                    "Holes/Instance/Custom": "Instance",
                    "Holes/Instance/MaskRCNN": "Instance",
                }.get(family)
                if mode:
                    self.model.addItem(
                        f"{mode} · {model_label(window.home, path)}",
                        dict(mode=mode, model=str(path)),
                    )
        form.addRow("Checkpoint", self.model)
        if stage == "refine":
            self.setWindowTitle("Refine panel with SAM")
            im = project["images"][project["index"]]
            self.seed = QCheckBox("Use the current panel polygon as a mask prompt")
            self.seed.setEnabled(inference.panel_of(im) is not None)
            self.seed.setChecked(self.seed.isEnabled())
            form.addRow(self.seed)
            for i in range(self.model.count()):
                if self.model.itemData(i)["sam"] == project["options"].get("sam"):
                    self.model.setCurrentIndex(i)
                    break
            form.addRow(QLabel(window.hw))
            form.addRow(
                QLabel("Current image only. Apply a preview to update the panel.")
            )
            footer = QHBoxLayout()
            footer.addStretch()
            button(footer, "Cancel", self.reject)
            button(footer, "Start preview", self.accept, True)
            form.addRow(footer)
            return
        self.scope = QComboBox()
        self.scope.addItems(
            ["Current image", f"Whole project ({len(project['images'])} images)"]
        )
        form.addRow("Run on", self.scope)
        form.addRow(QLabel(window.hw))
        form.addRow(
            QLabel(
                "Hole annotations will be preserved."
                if self.panel
                else "Requires a panel on each selected image. Panels will be preserved."
            )
        )
        footer = QHBoxLayout()
        footer.addStretch()
        button(footer, "Cancel", self.reject)
        button(footer, "Load and run", self.accept, True)
        form.addRow(footer)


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
        self.estimate = QLabel(
            "JPG and PNG files will be copied to local project storage."
        )
        form.addRow(self.estimate)
        self.source.editingFinished.connect(self.estimate_images)
        self.available = window.available
        self.home = window.home
        self.mode = QComboBox()
        self.mode.addItems(["Manual", "Panel only", "Semantic", "Instance"])
        form.addRow("Initial processing", self.mode)
        form.addRow(QLabel("Run models later on any image or the entire project."))
        self.sam = QComboBox()
        self.hole = QComboBox()
        for label, sam in sam_choices(window):
            self.sam.addItem(f"{label} · {self.label(Path(sam[1]))}", sam)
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
        return model_label(self.home, path)

    def update_mode(self, mode):
        self.hole.clear()
        for family, path in self.available:
            if family in (
                "Holes/Semantic/UNet",
                "Holes/Instance/MaskRCNN",
                "Holes/Instance/Custom",
                "Holes/Semantic/Custom",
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
            self.estimate_images()

    def estimate_images(self):
        path = Path(self.source.text())
        if not self.source.text().strip():
            self.estimate.setText("Select an image folder.")
            return
        try:
            files = db.files(path)
            size = sum(f.stat().st_size for f in files)
            free = shutil.disk_usage(
                self.home if self.home.exists() else self.home.parent
            ).free
        except OSError:
            self.estimate.setText("Cannot read folder or check available storage.")
            return
        self.estimate.setText(
            f"{len(files)} images  ·  {size / 2**20:.1f} MiB to copy  ·  {free / 2**30:.1f} GiB free locally"
            + ("  ·  Insufficient space" if size > free else "")
        )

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
        self.configured = None
        self.available = []
        self.hw = "Checking hardware…"
        self.sizes = []
        self.task = None
        self.project_lock = None
        self.setWindowTitle("Panel Annotator")
        self.resize(1360, 820)
        self.manager()
        QTimer.singleShot(0, self.refresh)

    def work(self, title, fn, done, failed=None, *, interruptible=False, owner=None):
        if self.task:
            return
        task = self.task = Task(fn, interruptible)
        if task.control:
            self.busy = InferenceDialog(self, title, task.control)
            task.plan.connect(self.busy.show_plan)
            task.tile.connect(self.busy.tile_status)
        else:
            self.busy = QProgressDialog(title, "", 0, 0, owner or self)
            self.busy.setCancelButton(None)
        self.busy.setWindowTitle("Panel Annotator")
        self.busy.setWindowModality(Qt.ApplicationModal)
        self.busy.setMinimumWidth(440)
        self.busy.show()
        self.centralWidget().setEnabled(False)
        task.report.connect(self.busy.setLabelText)

        def stop():
            self.busy.hide()
            self.busy.deleteLater()
            self.centralWidget().setEnabled(True)
            self.task = None
            result = task.take_result()
            task.deleteLater()
            self.last_error = task.error
            if task.error:
                error = QMessageBox(owner or self)
                error.setIcon(QMessageBox.Warning)
                error.setWindowTitle(title)
                error.setTextFormat(Qt.PlainText)
                error.setText(task.error[:650])
                error.setDetailedText(task.error)
                copy = error.addButton("Copy details", QMessageBox.ActionRole)
                error.addButton(QMessageBox.Close)
                error.exec()
                if error.clickedButton() is copy:
                    QApplication.clipboard().setText(task.error)
                if failed:
                    failed()
            else:
                done(result)

        task.finished.connect(stop)
        task.start()

    def lock_project(self, folder):
        if self.project_lock:
            return self.project_lock[0] == folder
        lock = QLockFile(str(folder / ".editor.lock"))
        lock.setStaleLockTime(0)
        if not lock.tryLock(0):
            QMessageBox.warning(
                self,
                "Project unavailable",
                "Another window may have this project open. Close it or check write permissions before retrying.",
            )
            return False
        self.project_lock = (folder, lock)
        return True

    def unlock_project(self):
        if self.project_lock:
            self.project_lock[1].unlock()
            self.project_lock = None

    def closeEvent(self, e):
        if self.task or (
            isinstance(self.centralWidget(), Editor)
            and not self.centralWidget().ready()
        ):
            e.ignore()
            return
        self.unlock_project()
        super().closeEvent(e)

    def manager(self):
        self.unlock_project()
        page = QWidget()
        self.setCentralWidget(page)
        box = QVBoxLayout(page)
        box.setContentsMargins(36, 32, 36, 24)
        box.setSpacing(20)
        head = QHBoxLayout()
        box.addLayout(head)
        head.addWidget(QLabel("<h1>Local projects</h1>Projects stored on this PC"))
        head.addStretch()
        self.choose_button = button(head, "Common folder…", self.choose)
        button(head, "Models", self.catalog)
        button(head, "Refresh", self.refresh)
        self.create_button = button(head, "＋ New project", self.new, True)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search projects")
        self.search.textChanged.connect(self.filter)
        filters = QHBoxLayout()
        filters.addWidget(self.search, 1)
        self.status_filter = QComboBox()
        self.status_filter.addItems(
            ["All statuses", "In review", "Pending transfer", "Completed"]
        )
        self.status_filter.currentIndexChanged.connect(self.filter)
        filters.addWidget(self.status_filter)
        box.addLayout(filters)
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
        self.connection.setTextFormat(Qt.RichText)
        self.connection.setWordWrap(True)
        self.connection.linkActivated.connect(self.open_common)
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
        self.status()

    def filter(self, *_):
        text = self.search.text().casefold()
        status = self.status_filter.currentText()
        shown = []
        for i, (_, p) in enumerate(self.entries):
            match = text in p["name"].casefold() and (
                not self.status_filter.currentIndex() or status == p["status"]
            )
            self.table.setRowHidden(i, not match)
            if match:
                shown.append(i)
        if shown and self.table.currentRow() not in shown:
            self.table.selectRow(shown[0])
        if not shown:
            self.table.setCurrentCell(-1, -1)
            self.preview.clear()
            self.summary.setText("No matching projects")
        self.resume.setVisible(bool(shown))
        self.import_button.setVisible(bool(shown))

    def select(self, i, *args):
        if i < 0:
            return
        folder, p = self.entries[i]
        im = p["images"][p["index"]]
        r = QImageReader(str(folder / "images" / im["filename"]))
        rotation = im.get("rotation", db.default_rotation(r.size()))
        size = self.preview.size()
        if rotation % 180:
            size.transpose()
        r.setScaledSize(r.size().scaled(size, Qt.KeepAspectRatio))
        self.preview.setPixmap(
            QPixmap.fromImage(r.read()).transformed(QTransform().rotate(-rotation))
        )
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
        if not self.lock_project(folder):
            return
        try:
            p = db.read(folder / "project.json")
            count = db.import_via(db.read(Path(filename)), p)
            db.dump(folder / "project.json", p)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as ex:
            self.unlock_project()
            return QMessageBox.warning(self, "Import failed", str(ex))
        QMessageBox.information(
            self, "Import complete", f"{count} matching images imported for review."
        )
        self.editor(folder)

    def open_selected(self, *args):
        i = self.table.currentRow()
        if i >= 0 and not self.table.isRowHidden(i):
            self.editor(self.entries[i][0])

    def open_common(self, *_):
        if self.configured and not QDesktopServices.openUrl(
            QUrl.fromLocalFile(str(self.configured))
        ):
            QMessageBox.warning(
                self,
                "Common folder",
                "Cannot open the saved folder. Reconnect and refresh.",
            )

    def status(self):
        configured = self.configured is not None
        self.create_button.setEnabled(configured)
        self.table.setEnabled(configured)
        self.resume.setEnabled(configured)
        self.import_button.setEnabled(configured)
        self.choose_button.setObjectName("" if configured else "primary")
        self.choose_button.setText(
            "Change common folder…" if configured else "Set common folder…"
        )
        self.choose_button.style().polish(self.choose_button)
        if not self.entries:
            self.summary.setText(
                "Create a new project to begin."
                if configured
                else "Set a common folder once.\nThen you can work offline."
            )
        if configured:
            state = "Connected" if self.common else "Offline"
            label = f'{state} · <a style="color:#19dfee" href="folder">{escape(str(self.configured))}</a>'
        else:
            label = "Choose a common folder to start. A local folder also works."
        self.connection.setText(
            f"{label}    |    {len(self.available)} checkpoints found    |    {escape(self.hw)}"
        )

    def choose(self):
        root = QFileDialog.getExistingDirectory(
            self, "Choose or create the common folder"
        )
        if root:
            self.refresh(Path(root))

    def refresh(self, selected=None, then=None):
        def scan(report):
            local = [*db.models(self.home), *packages.tested(self.home)]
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
            if self.common:
                self.configured = self.common
            elif self.config.exists():
                try:
                    self.configured = Path(db.read(self.config)["root"])
                except (ValueError, KeyError, OSError):
                    self.configured = None
            if not isinstance(self.centralWidget(), Editor):
                self.status()
            if err:
                QMessageBox.warning(
                    self, "Offline", err + "\nLocal projects remain available."
                )
            elif selected:
                self.catalog()
            if then:
                then()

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

        package_controls(self, d, box)
        button(box, "Import local checkpoint…", local)
        button(box, "Close", d.accept, True)
        d.exec()

    def new(self):
        self.refresh(then=self.new_dialog)

    def new_dialog(self):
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
        if not self.lock_project(folder):
            return
        try:
            p = db.read(folder / "project.json")
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Cannot open project", str(exc))
            return self.manager()

        for im in p["images"]:
            im.setdefault(
                "pending_holes",
                p["options"]["mode"] in ("Semantic", "Instance")
                and not im["processed"],
            )
            if "sha256" not in im:
                try:
                    db.bind_original(folder, im)
                except (OSError, ValueError) as exc:
                    QMessageBox.warning(self, "Check original", str(exc))
                    return self.manager()

        def process(options=None, indices=None):
            def go(report):
                if options:
                    db.cache_project_models(self.home, self.common, options)

                def execute(device=None):
                    if options:
                        return inference.run_selected(
                            folder, p, report, options, indices, device
                        )
                    return inference.run(folder, p, report, device)

                try:
                    return execute()
                except RuntimeError as ex:
                    if "out of memory" not in str(ex).lower():
                        raise
                report("GPU memory exhausted · retrying on CPU")
                return execute("cpu")

            def loaded(msg):
                if msg:
                    QMessageBox.information(self, "Panel review", msg)
                self.editor(folder)

            self.work(
                "Loading trusted models…",
                go,
                loaded,
                lambda: self.editor(folder),
                interruptible=True,
            )

        if start:
            return process()
        ed = Editor(folder, p)
        self.setCentralWidget(ed)
        ed.back.connect(self.manager)
        ed.process.connect(process)

        def show_preview(result=(None, None)):
            preview = PanelDialog(self, ed.c, *result)
            accepted = preview.exec()
            preview.session = None
            preview.deleteLater()
            if accepted:
                ed.apply_panel(preview.panel)

        def choose_model(stage):
            dialog = RunModel(self, stage, p)
            if not dialog.model.count():
                driver = (
                    "Panel/SAM/vit_b, vit_l or vit_h"
                    if dialog.panel
                    else "Holes/Semantic/UNet or Holes/Instance/MaskRCNN"
                )
                return QMessageBox.warning(
                    self,
                    "No supported checkpoint",
                    f"Place a trusted .pth file under Models/{driver}, or import locally in Projects → Models."
                    + (
                        ""
                        if dialog.panel
                        else " For custom packages, use Models → Test Model first."
                    ),
                )
            if not dialog.exec():
                return
            if stage == "refine":
                seed = dialog.seed.isChecked()
                options = dialog.model.currentData()
                im = ed.c.im.copy()

                def prepare(report):
                    return start_session(
                        self.home, self.common, folder, im, options, seed, report
                    )

                return self.work("Loading SAM for refinement…", prepare, show_preview)
            indices = (
                list(range(len(p["images"])))
                if dialog.scope.currentIndex()
                else [p["index"]]
            )
            targets = [p["images"][i] for i in indices]
            panel = stage == "panel"
            if not panel and any(inference.panel_of(im) is None for im in targets):
                return QMessageBox.warning(
                    self, "Missing panels", "Run SAM or draw the missing panels first."
                )
            existing = sum(
                any(
                    (r["region_attributes"]["type"] == "panel") == panel
                    for r in im["regions"]
                )
                for im in targets
            )
            if existing or any(im["approved"] for im in targets):
                layer = "panel" if panel else "hole"
                message = f"Replace {layer} annotations on {len(indices)} image(s), including manual edits? Successful results require approval again. The previous project is saved to before-inference.json."
                if (
                    QMessageBox.question(
                        self,
                        "Replace annotations?",
                        message,
                        QMessageBox.Yes | QMessageBox.No,
                        QMessageBox.No,
                    )
                    != QMessageBox.Yes
                ):
                    return
            opts = dialog.model.currentData()
            opts["threshold"] = p["options"].get("threshold", 0.5)
            process(opts, indices)

        def change_threshold(value):
            indices = [i for i, im in enumerate(p["images"]) if im["processed"]]
            if not indices:
                p["options"]["threshold"] = value
                ed.save()
                return
            opts = p.get("last_holes", p["options"])
            if opts["mode"] not in ("Semantic", "Instance"):
                return
            process(
                dict(
                    mode=opts["mode"],
                    model=opts["model"],
                    threshold=value,
                    reuse_models=True,
                ),
                indices,
            )

        ed.threshold_changed.connect(change_threshold)

        def request(stage):
            if stage == "simplify":
                if inference.panel_of(ed.c.im) is None:
                    ed.info.setText("Draw or detect a panel before simplifying it.")
                    return
                show_preview()
            else:
                self.refresh(then=lambda: choose_model(stage))

        ed.request.connect(request)

        def finish():
            p["status"] = "Pending transfer"
            if not ed.save():
                return
            if not self.common:
                QMessageBox.information(
                    self,
                    "Pending transfer",
                    "Connect the common folder, reopen and finish to retry.",
                )
                return self.manager()

            def ok(_):
                p["status"] = "Completed"
                p["destination"] = str(self.common)
                if ed.save():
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
    # Destroy child dialogs and their signal connections while Qt is still running.
    app.aboutToQuit.connect(win.deleteLater)
    win.showMaximized()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
