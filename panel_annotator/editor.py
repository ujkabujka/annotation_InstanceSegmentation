from functools import lru_cache
from math import ceil

from PySide6.QtCore import (
    QObject,
    QRectF,
    QSize,
    Qt,
    QThreadPool,
    Signal,
    Slot,
)
from PySide6.QtGui import (
    QColor,
    QIcon,
    QImage,
    QImageReader,
    QPainter,
    QPen,
    QPixmap,
    QShortcut,
    QTransform,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from .canvas import Canvas
from .inference import panel_of
from .storage import bind_original, default_rotation, dump, reviewable, via


def button(layout, text, slot, primary=False):
    b = QPushButton(text)
    b.clicked.connect(lambda: slot())
    if primary:
        b.setObjectName("primary")
    layout.addWidget(b)
    return b


class ThumbnailLoader(QObject):
    ready = Signal(int, QImage, int)

    @staticmethod
    @lru_cache(maxsize=128)
    def decode(path, mtime_ns, byte_count):
        # Only scaled QImages are shared between projects, never full pixmaps.
        reader = QImageReader(str(path))
        size = reader.size()
        if not size.isValid():
            return QImage(), 0
        reader.setScaledSize(size.scaled(QSize(80, 80), Qt.KeepAspectRatio))
        return reader.read(), default_rotation(size)

    def load(self, index, path):
        def read():
            try:
                stat = path.stat()
                image, angle = self.decode(path, stat.st_mtime_ns, stat.st_size)
            except OSError:
                image, angle = QImage(), 0
            self.ready.emit(index, image, angle)

        QThreadPool.globalInstance().start(read)


def guide_rect(grid, index):
    x, y, width, height = grid["bounds"]
    w, h = grid["tile"]
    row, col = divmod(index, grid["columns"])
    if row % 2:
        col = grid["columns"] - 1 - col
    return QRectF(
        x + min(col * w * 0.85, width - w), y + min(row * h * 0.85, height - h), w, h
    )


class Navigator(QWidget):
    def __init__(self, canvas):
        super().__init__()
        self.c = canvas
        self.setFixedSize(216, 206)
        canvas.moved.connect(self.update)

    def paintEvent(self, e):
        if not self.c.im:
            return
        p = QPainter(self)
        orientation = self.c.orientation()
        bounds = orientation.mapRect(self.c.sceneRect())
        scale = min(self.width() / bounds.width(), self.height() / bounds.height())
        p.translate(self.width() / 2, self.height() / 2)
        p.scale(scale, scale)
        p.translate(-bounds.center())
        p.setWorldTransform(orientation, True)
        self.inverse = p.worldTransform().inverted()[0]
        p.drawPixmap(self.c.sceneRect(), self.thumb, QRectF(self.thumb.rect()))
        grid = self.c.im.get("review")
        if grid:
            inverse = orientation.inverted()[0]
            # Once a row is complete the overlapping tiles form a single strip.
            complete, partial = divmod(grid["visited"], grid["columns"])
            tint = QColor(50, 220, 140, 65)
            if complete:
                last = complete * grid["columns"] - 1
                strip = guide_rect(grid, 0).united(guide_rect(grid, last))
                strip.setWidth(grid["bounds"][2])
                p.fillRect(inverse.mapRect(strip), tint)
            if partial:
                first = complete * grid["columns"]
                strip = guide_rect(grid, first).united(
                    guide_rect(grid, first + partial - 1)
                )
                p.fillRect(inverse.mapRect(strip), tint)
        p.setPen(QPen(QColor("#00eaff"), 2 / scale))
        p.drawRect(
            self.c.mapToScene(self.c.viewport().rect())
            .boundingRect()
            .intersected(self.c.sceneRect())
        )

    def mousePressEvent(self, e):
        if hasattr(self, "inverse"):
            self.c.centerOn(self.inverse.map(e.position()))

    mouseMoveEvent = mousePressEvent


class Editor(QWidget):
    back = Signal()
    process = Signal()
    request = Signal(str)
    threshold_changed = Signal(float)
    finish = Signal()

    def __init__(self, folder, p):
        super().__init__()
        self.folder, self.p = folder, p
        self.snapshot_cache = {}
        self.c = c = Canvas()
        self.index = None
        self.unsaved = False
        base = QVBoxLayout(self)
        top = QHBoxLayout()
        base.addLayout(top)
        button(top, "‹ Projects", self.leave)
        top.addWidget(QLabel(p["name"]))
        top.addStretch()
        for name, fn, key in [
            ("Undo", c.undo, "Ctrl+Z"),
            ("Redo", lambda: c.undo(True), "Ctrl+Y"),
            ("Copy", c.copy, "Ctrl+C"),
            ("Paste", c.paste, "Ctrl+V"),
            ("Fit image", c.fit, "F"),
            ("Magnifier", self.loupe, "M"),
            ("Save VIA", self.export, "Ctrl+S"),
        ]:
            button(top, name, fn).setToolTip(key)
            QShortcut(key, self, activated=fn)
        button(top, "↶ 90°", self.rotate_left).setToolTip(
            "Rotate view counterclockwise (R)"
        )
        QShortcut("R", self, activated=self.rotate_left)
        actions = QHBoxLayout()
        base.addLayout(actions)
        for stage, label in [("panel", "Run SAM…"), ("holes", "Find holes…")]:
            button(actions, label, lambda stage=stage: self.ask_model(stage))
        button(actions, "Threshold", self.threshold)
        if p["options"]["mode"] != "Manual":
            button(actions, "Run pending", self.pending)
        button(actions, "Review manually", self.manual).setToolTip(
            "Skip unfinished automatic hole detection on this image"
        )
        actions.addStretch()
        button(actions, "Auto portrait", self.auto_portrait).setToolTip(
            "Restore the clockwise portrait default on this image"
        )
        self.retry = button(actions, "Retry save", self.save)
        self.retry.hide()
        button(top, "Finish project", self.done, True)
        row = QHBoxLayout()
        base.addLayout(row, 1)
        self.images = QListWidget()
        self.images.setFixedWidth(204)
        self.images.setIconSize(QSize(42, 54))
        self.loader = ThumbnailLoader()
        self.loader.ready.connect(self.thumbnail_ready)
        self.images.addItems([im["filename"] for im in p["images"]])
        row.addWidget(self.images)
        tools = QVBoxLayout()
        row.addLayout(tools)
        self.tools = {}
        for name, key in [
            ("Select", "V"),
            ("Pan", ""),
            ("Circle", "1"),
            ("Ellipse", "2"),
            ("Polygon", "3"),
        ]:
            fn = lambda n=name: self.tool(n)
            b = button(tools, name + "  " + key, fn)
            self.tools[name] = b
            b.setCheckable(True)
            if key:
                QShortcut(key, self, activated=fn)
        tools.addSpacing(14)
        button(tools, "Draw panel", self.draw_panel)
        button(tools, "Refine SAM…", lambda: self.ask_model("refine")).setToolTip(
            "Refine the current image with positive and negative SAM prompts"
        )
        button(tools, "Simplify…", lambda: self.ask_model("simplify")).setToolTip(
            "Preview fewer panel vertices without loading SAM"
        )
        tools.addStretch()
        row.addWidget(c, 1)
        side = QVBoxLayout()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(264)
        sidebar = QWidget()
        sidebar.setLayout(side)
        scroll.setWidget(sidebar)
        row.addWidget(scroll)
        self.nav = Navigator(c)
        button(side, "Navigator   ▾", lambda: self.nav.setVisible(self.nav.isHidden()))
        side.addWidget(self.nav)
        self.area = QLabel()
        side.addWidget(self.area)
        self.guide_zoom = QComboBox()
        for zoom in (1, 2, 4, 8):
            self.guide_zoom.addItem(f"Review at {zoom * 100}%", zoom)
        self.guide_zoom.setCurrentIndex(1)
        side.addWidget(self.guide_zoom)
        self.panel_scope = QCheckBox("Panel bounds only")
        side.addWidget(self.panel_scope)
        self.start_guide = button(side, "Start guided review", self.guide)
        self.area.setToolTip("Green shows visited areas. Approval is separate.")
        nav = QHBoxLayout()
        side.addLayout(nav)
        for label, key, delta in [("Previous", "B", -1), ("Next area", "N", 1)]:
            fn = lambda d=delta: self.step(d)
            button(nav, label, fn)
            QShortcut(key, self, activated=fn)
        self.edit_panel = QCheckBox("Edit panel")
        self.edit_panel.toggled.connect(self.panel)
        c.panel_requested.connect(lambda: self.edit_panel.setChecked(True))
        side.addWidget(self.edit_panel)
        side.addWidget(QLabel("Drawing category"))
        self.cat = QComboBox()
        self.cat.addItems(p["categories"])
        self.cat.currentTextChanged.connect(self.category)
        side.addWidget(self.cat)
        button(side, "Apply to selection", self.assign)
        button(side, "+ Add category", self.add)
        self.rename_button = button(side, "Rename category…", self.rename)
        self.rename_button.setEnabled(False)
        self.checks = {}
        for name in ["panel"] + p["categories"]:
            self.check(side, name)
        self.side = side
        side.addStretch()
        foot = QHBoxLayout()
        base.addLayout(foot)
        self.info = QLabel()
        self.zoom = QLabel()
        foot.addWidget(self.info, 1)
        foot.addWidget(self.zoom)
        button(foot, "Approve && Next", self.approve, True)
        QShortcut("Ctrl+Return", self, activated=self.approve)
        c.notice.connect(self.info.setText)
        c.moved.connect(lambda: self.zoom.setText(f"{c.zoom * 100:.0f}%"))
        c.changed.connect(self.change)
        self.images.currentRowChanged.connect(self.open)
        self.tool("Select")
        self.images.setCurrentRow(p["index"])
        self.next_thumbnail(0)

    def next_thumbnail(self, index):
        if index < self.images.count():
            im = self.p["images"][index]
            self.images.item(index).setToolTip(im["filename"])
            self.loader.load(index, self.folder / "images" / im["filename"])

    @Slot(int, QImage, int)
    def thumbnail_ready(self, index, image, default):
        if not image.isNull():
            self.set_thumbnail(index, QPixmap.fromImage(image), default)
        self.next_thumbnail(index + 1)

    def set_thumbnail(self, index, pix, default):
        rotation = self.p["images"][index].get("rotation", default)
        self.images.item(index).setIcon(
            QIcon(pix.transformed(QTransform().rotate(-rotation)))
        )

    def ready(self):
        if not self.c.im:
            return True
        if self.c.points:
            self.info.setText("Finish the polygon with Enter or cancel with Esc first.")
            self.c.setFocus()
            return False
        self.remember()
        return self.save()

    def leave(self):
        if self.ready():
            self.back.emit()

    def rotate_left(self):
        if self.c.im:
            self.set_rotation((self.c.im["rotation"] + 90) % 360)

    def auto_portrait(self):
        if self.c.im:
            self.set_rotation(default_rotation(self.c.sceneRect().size()))

    def set_rotation(self, angle):
        im = self.c.im
        if im["rotation"] == angle:
            return
        im["rotation"] = angle
        im.pop("area", None)
        im.pop("review", None)
        self.set_thumbnail(self.index, self.nav.thumb, 0)
        im.pop("view", None)
        self.restore()
        self.save()

    def ask_model(self, stage):
        if self.c.im and self.ready():
            self.request.emit(stage)

    def manual(self):
        im = self.c.im
        if not im or not im.get("pending_holes") or im["processed"]:
            return self.info.setText("No pending hole detection for this image.")
        if (
            QMessageBox.question(
                self,
                "Manual review",
                "Skip automatic holes for this image? You must check and approve it manually.",
            )
            == QMessageBox.Yes
        ):
            im.update(pending_holes=False, approved=False)
            self.save()

    def loupe(self):
        self.c.loupe = not self.c.loupe
        self.c.viewport().update()

    def tool(self, n):
        if self.c.points or (self.c.panel and n in ("Circle", "Ellipse")):
            self.info.setText(
                "Finish or cancel your polygon first, or leave panel editing."
            )
            n = self.c.tool
        else:
            self.c.set_tool(n)
            if n in ("Polygon", "Circle", "Ellipse"):
                self.checks["panel" if self.c.panel else self.c.category].setChecked(
                    True
                )
        for k, b in self.tools.items():
            b.setChecked(n == k)

    def draw_panel(self):
        if self.c.im and not self.c.points:
            self.edit_panel.setChecked(True)
            self.tool("Polygon")
            self.info.setText(
                "Click vertices, then Enter to replace the panel. Esc cancels drawing."
            )

    def apply_panel(self, panel):
        self.edit_panel.setChecked(True)
        self.checks["panel"].setChecked(True)
        self.tool("Select")
        self.c.apply_panel(panel)

    def panel(self, on):
        if self.c.points:
            self.edit_panel.blockSignals(True)
            self.edit_panel.setChecked(not on)
            self.edit_panel.blockSignals(False)
            self.info.setText("Finish or cancel your polygon first.")
            return
        if on:
            self.checks["panel"].setChecked(True)
        self.c.panel = on
        self.was_missing = panel_of(self.c.im) is None if self.c.im else True
        self.tool("Polygon" if on and self.was_missing else "Select")
        if on and not self.was_missing:
            self.info.setText(
                "Drag vertices · Ctrl+click edge to add · Shift+click vertex to remove · Uncheck Edit panel for holes"
            )
        elif not self.unsaved:
            self.info.clear()

    def category(self, name):
        self.rename_button.setEnabled(name not in ("hole", "natural"))
        self.c.category = name
        self.checks[name].setChecked(True)

    def check(self, side, name):
        b = QCheckBox(name)
        b.setChecked(True)

        def show(on):
            name = b.property("category")
            if on:
                self.c.hidden.discard(name)
            else:
                self.c.hidden.add(name)
            self.c.selected.clear()
            self.c.viewport().update()

        b.setProperty("category", name)
        b.toggled.connect(show)
        side.addWidget(b)
        self.checks[name] = b

    def category_name(self, old=""):
        name, ok = QInputDialog.getText(
            self,
            "Rename category" if old else "New category",
            "Project category name",
            text=old,
        )
        name = name.strip()
        if not ok or name == old:
            return None
        if (
            not name
            or name in {"1", "2", "3"}
            or any(
                name.casefold() == key.casefold() for key in self.checks if key != old
            )
        ):
            self.info.setText("Choose a unique name. VIA reserves 1, 2 and 3.")
            return None
        return name

    def add(self):
        name = self.category_name()
        if name:
            self.p["categories"].append(name)
            self.check(self.side, name)
            self.cat.addItem(name)
            self.cat.setCurrentText(name)
            self.save()

    def rename(self):
        old = self.cat.currentText()
        if old in ("hole", "natural") or not self.ready():
            return
        name = self.category_name(old)
        if not name:
            return
        affected = [
            im
            for im in self.p["images"]
            if any(r["region_attributes"]["type"] == old for r in im["regions"])
        ]
        if (
            affected
            and QMessageBox.question(
                self,
                "Rename category",
                f"Rename across {len(affected)} image(s)? Affected images will require approval again.",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            != QMessageBox.Yes
        ):
            return

        def rename_regions(regions):
            for region in regions:
                attrs = region["region_attributes"]
                if attrs["type"] == old:
                    attrs["type"] = name

        self.snapshot_cache.clear()
        for im in affected:
            rename_regions(im["regions"])
            im["approved"] = False
            im["changes"] += 1
        for records in [*self.c.history, *self.c.future, self.c.clip]:
            rename_regions(records)
        self.p["status"] = "In review"
        index = self.cat.currentIndex()
        self.p["categories"][index] = name
        check = self.checks.pop(old)
        check.setProperty("category", name)
        self.checks[name] = check
        self.c.hidden.discard(old)
        self.cat.setItemText(index, name)
        self.category(name)
        self.save()

    def assign(self):
        if self.c.selected and not self.c.panel:
            self.checks[self.c.category].setChecked(True)
            self.c.commit(
                [
                    dict(
                        r,
                        region_attributes=dict(
                            r["region_attributes"], type=self.c.category
                        ),
                    )
                    if i in self.c.selected
                    else r
                    for i, r in enumerate(self.c.im["regions"])
                ]
            )

    def remember(self):
        if self.c.im:
            pt = self.c.mapToScene(self.c.viewport().rect().center())
            self.c.im["view"] = [pt.x(), pt.y(), self.c.zoom]

    def open(self, i):
        if i < 0:
            return
        if self.index is not None and not self.ready():
            self.images.blockSignals(True)
            self.images.setCurrentRow(self.index)
            self.images.blockSignals(False)
            return
        im = self.p["images"][i]
        pix = QPixmap(str(self.folder / "images" / im["filename"]))
        if pix.isNull():
            QMessageBox.warning(self, "Image unavailable", im["filename"])
            self.images.blockSignals(True)
            self.images.setCurrentRow(self.index if self.index is not None else -1)
            self.images.blockSignals(False)
            return
        self.index = self.p["index"] = i
        self.edit_panel.setChecked(False)
        self.nav.thumb = pix.scaled(
            self.nav.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.c.load(im, pix)
        self.was_missing = panel_of(im) is None
        self.restore()
        self.c.setFocus()
        self.save()

    def restore(self):
        if not self.c.im:
            return
        if "view" in self.c.im:
            x, y, s = self.c.im["view"]
            self.c.setTransform(self.c.orientation())
            self.c.scale(s, s)
            self.c.centerOn(x, y)
        else:
            self.c.fit()
        self.c.moved.emit()
        grid = self.c.im.get("review")
        if grid:
            self.guide_zoom.setCurrentIndex(self.guide_zoom.findData(grid["zoom"]))
            self.panel_scope.setChecked(grid["panel"])
        self.update_area()

    def change(self):
        if self.c.panel and self.c.im.get("review", {}).get("panel"):
            self.c.im.pop("review", None)
            self.update_area()
        if not self.c.panel:
            self.p["locked"] = True
        self.p["status"] = "In review"
        if not self.save():
            return
        if self.c.panel and panel_of(self.c.im) is not None:
            missing = self.was_missing
            self.was_missing = False
            if missing:
                self.edit_panel.setChecked(False)
            elif self.c.tool == "Polygon":
                self.tool("Select")
                self.info.setText("Panel updated. Drag a vertex to adjust it.")
            if (
                missing
                and self.p["options"]["mode"] in ("Semantic", "Instance")
                and not any(panel_of(i) is None for i in self.p["images"])
                and any(
                    not i["processed"] and i.get("pending_holes", True)
                    for i in self.p["images"]
                )
            ):
                self.pending()

    def save(self):
        if not self.c.im:
            return
        try:
            dump(self.folder / "project.json", self.p, self.snapshot_cache)
        except (OSError, ValueError) as exc:
            self.unsaved = True
            self.retry.show()
            self.info.setText(f"UNSAVED · {exc}")
            return False
        self.retry.hide()
        self.unsaved = False
        for i, im in enumerate(self.p["images"]):
            prefix = "✓ " if im["approved"] else ("! " if panel_of(im) is None else "")
            self.images.item(i).setText(prefix + im["filename"])
        for k, b in self.checks.items():
            count = sum(
                r["region_attributes"]["type"] == k for r in self.c.im["regions"]
            )
            b.setText(f"{k}    {count}")
        self.info.setText(
            "Saved locally   ·   "
            + self.c.im["filename"]
            + "   ·   "
            + (
                "Edit panel to draw a boundary"
                if panel_of(self.c.im) is None
                else "Alt+drag to move   ·   Shift+drag to resize"
            )
        )

        return True

    def approve(self):
        if not self.c.im:
            return
        if self.c.points:
            return self.info.setText("Complete the polygon first")
        try:
            reviewable(self.c.im, self.p["categories"])
            bind_original(self.folder, self.c.im)
        except (OSError, ValueError) as e:
            return self.info.setText(str(e))
        prev = self.c.im["approved"], self.p["locked"]
        self.c.im["approved"] = True
        self.p["locked"] = True
        if not self.save():
            self.c.im["approved"], self.p["locked"] = prev
            return
        if self.index + 1 < self.images.count():
            self.images.setCurrentRow(self.index + 1)

    def threshold(self):
        if self.p["locked"]:
            return self.info.setText("Threshold locked after edits or approval")
        opts = self.p["options"]
        value, ok = QInputDialog.getDouble(
            self,
            "Project threshold",
            "Recompute each processed image with its previous model",
            opts.get("threshold", 0.5),
            0.01,
            0.99,
            2,
        )
        if ok and value != opts.get("threshold", 0.5):
            if self.ready():
                self.threshold_changed.emit(value)

    def pending(self):
        if self.ready():
            self.process.emit()

    def done(self):
        if not self.ready():
            return
        if not all(i["approved"] for i in self.p["images"]):
            return self.info.setText("Approve all images before transfer")
        if (
            QMessageBox.question(
                self,
                "Finish project",
                "Transfer original images, VIA annotations and review summary?",
            )
            == QMessageBox.Yes
        ):
            self.finish.emit()

    def export(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Export VIA", "via_annotations.json", "JSON (*.json)"
        )
        if path:
            from pathlib import Path

            dump(Path(path), via(self.p))

    def update_area(self):
        grid = self.c.im.get("review")
        self.start_guide.setText(
            "Restart guided review" if grid else "Start guided review"
        )
        self.area.setText(
            f"Area {grid['index'] + 1} of {grid['count']}" if grid else "Guided review"
        )
        self.nav.update()

    def guide(self):
        c = self.c
        if not c.im:
            return
        rect = c.sceneRect()
        if self.panel_scope.isChecked():
            panel = panel_of(c.im)
            if panel is None:
                return self.info.setText("Draw or detect a panel first.")
            left, top = panel.min(axis=0)
            right, bottom = panel.max(axis=0)
            rect = QRectF(
                float(left),
                float(top),
                float(right - left + 1),
                float(bottom - top + 1),
            ).intersected(rect)
        transform = c.orientation()
        bounds = transform.mapRect(rect)
        zoom = self.guide_zoom.currentData()
        c.setTransform(transform)
        c.scale(zoom, zoom)
        w = min(bounds.width(), max(1, (c.viewport().width() - 20) / zoom))
        h = min(bounds.height(), max(1, (c.viewport().height() - 20) / zoom))
        nx = max(1, ceil((bounds.width() - w) / (0.85 * w)) + 1)
        ny = max(1, ceil((bounds.height() - h) / (0.85 * h)) + 1)
        c.im["review"] = dict(
            bounds=list(bounds.getRect()),
            tile=[w, h],
            columns=nx,
            count=nx * ny,
            index=0,
            visited=0,
            zoom=zoom,
            panel=self.panel_scope.isChecked(),
        )
        self.step(0)

    def step(self, d):
        c = self.c
        if not c.im:
            return
        grid = c.im.get("review")
        if (
            not grid
            or grid["zoom"] != self.guide_zoom.currentData()
            or grid["panel"] != self.panel_scope.isChecked()
        ):
            return self.guide()
        transform = c.orientation()
        c.setTransform(transform)
        zoom = grid["zoom"]
        c.scale(zoom, zoom)
        w, h = grid["tile"]
        if d and (c.viewport().width() < w * zoom or c.viewport().height() < h * zoom):
            self.guide()
            return self.info.setText(
                "Smaller viewport · restarted review to avoid gaps"
            )
        index = grid["index"] = max(0, min(grid["count"] - 1, grid["index"] + d))
        grid["visited"] = max(grid["visited"], index + 1)
        c.centerOn(transform.inverted()[0].map(guide_rect(grid, index).center()))
        c.moved.emit()
        self.update_area()
        self.remember()
