from math import ceil

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap, QShortcut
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
    QVBoxLayout,
    QWidget,
)

from .canvas import Canvas
from .inference import panel_of
from .storage import dump, validate, via


def button(layout, text, slot, primary=False):
    b = QPushButton(text)
    b.clicked.connect(lambda: slot())
    if primary:
        b.setObjectName("primary")
    layout.addWidget(b)
    return b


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
        size = self.c.sceneRect().size()
        self.factor = min(self.width() / size.width(), self.height() / size.height())
        self.delta = QPointF(
            (self.width() - size.width() * self.factor) / 2,
            (self.height() - size.height() * self.factor) / 2,
        )
        p.translate(self.delta)
        p.scale(self.factor, self.factor)
        p.drawPixmap(self.c.sceneRect(), self.thumb, QRectF(self.thumb.rect()))
        p.setPen(QPen(QColor("#00eaff"), 2 / self.factor))
        p.drawRect(
            self.c.mapToScene(self.c.viewport().rect())
            .boundingRect()
            .intersected(self.c.sceneRect())
        )

    def mousePressEvent(self, e):
        self.c.centerOn((e.position() - self.delta) / self.factor)

    mouseMoveEvent = mousePressEvent


class Editor(QWidget):
    back = Signal()
    process = Signal()
    finish = Signal()

    def __init__(self, folder, p):
        super().__init__()
        self.folder, self.p = folder, p
        self.c = c = Canvas()
        self.index = None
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
        if p["options"]["mode"] != "Manual":
            if p["options"]["mode"] != "Panel only":
                button(top, "Threshold", self.threshold)
            button(top, "Run pending", self.pending)
        button(top, "Finish project", self.done, True)
        row = QHBoxLayout()
        base.addLayout(row, 1)
        self.images = QListWidget()
        self.images.setFixedWidth(186)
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
        tools.addStretch()
        row.addWidget(c, 1)
        side = QVBoxLayout()
        row.addLayout(side)
        self.nav = Navigator(c)
        button(side, "Navigator   ▾", lambda: self.nav.setVisible(self.nav.isHidden()))
        side.addWidget(self.nav)
        self.area = QLabel()
        side.addWidget(self.area)
        button(side, "Start guided review", self.guide)
        nav = QHBoxLayout()
        side.addLayout(nav)
        for label, key, delta in [("Previous", "B", -1), ("Next area", "N", 1)]:
            fn = lambda d=delta: self.step(d)
            button(nav, label, fn)
            QShortcut(key, self, activated=fn)
        self.edit_panel = QCheckBox("Edit panel")
        self.edit_panel.toggled.connect(self.panel)
        side.addWidget(self.edit_panel)
        side.addWidget(QLabel("Drawing category"))
        self.cat = QComboBox()
        self.cat.addItems(p["categories"])
        self.cat.currentTextChanged.connect(self.category)
        side.addWidget(self.cat)
        button(side, "Apply to selection", self.assign)
        button(side, "+ Add category", self.add)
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
        c.moved.connect(lambda: self.zoom.setText(f"{c.transform().m11() * 100:.0f}%"))
        c.changed.connect(self.change)
        self.images.currentRowChanged.connect(self.open)
        self.tool("Select")
        self.images.setCurrentRow(p["index"])

    def leave(self):
        self.remember()
        self.save()
        self.back.emit()

    def loupe(self):
        self.c.loupe = not self.c.loupe
        self.c.viewport().update()

    def tool(self, n):
        if self.c.panel and n in ("Circle", "Ellipse"):
            return
        self.c.set_tool(n)
        for k, b in self.tools.items():
            b.setChecked(n == k)

    def panel(self, on):
        self.c.panel = on
        self.was_missing = panel_of(self.c.im) is None if self.c.im else True
        self.tool("Polygon" if on and panel_of(self.c.im) is None else "Select")

    def category(self, name):
        self.c.category = name
        self.checks[name].setChecked(True)

    def check(self, side, name):
        b = QCheckBox(name)
        b.setChecked(True)

        def show(on):
            if on:
                self.c.hidden.discard(name)
            else:
                self.c.hidden.add(name)
            self.c.cancel()

        b.toggled.connect(show)
        side.addWidget(b)
        self.checks[name] = b

    def add(self):
        name, ok = QInputDialog.getText(self, "New category", "Name")
        name = name.strip()
        if ok and name and name.casefold() not in [x.casefold() for x in self.checks]:
            self.p["categories"].append(name)
            self.check(self.side, name)
            self.cat.addItem(name)
            self.cat.setCurrentText(name)
            self.save()

    def assign(self):
        if self.c.selected and not self.c.panel:
            self.c.commit(
                [
                    dict(r, region_attributes={"type": self.c.category})
                    if i in self.c.selected
                    else r
                    for i, r in enumerate(self.c.im["regions"])
                ]
            )

    def remember(self):
        if self.c.im:
            pt = self.c.mapToScene(self.c.viewport().rect().center())
            self.c.im["view"] = [pt.x(), pt.y(), self.c.transform().m11()]

    def open(self, i):
        if i < 0:
            return
        self.remember()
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
            self.c.resetTransform()
            self.c.scale(s, s)
            self.c.centerOn(x, y)
        else:
            self.c.fit()
        self.nav.update()
        self.area.setText("Guided review")

    def change(self):
        if not self.c.panel:
            self.p["locked"] = True
        self.p["status"] = "In review"
        self.save()
        if self.c.panel and panel_of(self.c.im) is not None:
            missing = self.was_missing
            self.edit_panel.setChecked(False)
            if (
                missing
                and self.p["options"]["mode"] in ("Semantic", "Instance")
                and not any(panel_of(i) is None for i in self.p["images"])
                and any(not i["processed"] for i in self.p["images"])
            ):
                self.pending()

    def save(self):
        if not self.c.im:
            return
        dump(self.folder / "project.json", self.p)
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

    def approve(self):
        if self.c.points:
            return self.info.setText("Complete the polygon first")
        try:
            validate(self.c.im)
        except ValueError as e:
            return self.info.setText(str(e))
        self.c.im["approved"] = True
        self.p["locked"] = True
        self.save()
        if self.index + 1 < self.images.count():
            self.images.setCurrentRow(self.index + 1)

    def threshold(self):
        if self.p["locked"]:
            return self.info.setText("Threshold locked after edits or approval")
        opts = self.p["options"]
        value, ok = QInputDialog.getDouble(
            self,
            "Project threshold",
            "Recompute hole predictions for all images",
            opts["threshold"],
            0.01,
            0.99,
            2,
        )
        if ok and value != opts["threshold"]:
            opts["threshold"] = value
            for im in self.p["images"]:
                im["processed"] = False
                im["regions"] = [
                    r
                    for r in im["regions"]
                    if r["region_attributes"]["type"] == "panel"
                ]
            self.pending()

    def pending(self):
        self.save()
        self.process.emit()

    def done(self):
        if self.c.points or not all(i["approved"] for i in self.p["images"]):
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

    def guide(self):
        self.c.im["area"] = 0
        self.step(0)

    def step(self, d):
        c = self.c
        if "area" not in c.im:
            return self.guide()
        w, h = max(1, c.viewport().width() / 2), max(1, c.viewport().height() / 2)
        nx = max(1, ceil((c.sceneRect().width() - w) / (0.85 * w)) + 1)
        ny = max(1, ceil((c.sceneRect().height() - h) / (0.85 * h)) + 1)
        i = c.im["area"] = max(0, min(nx * ny - 1, c.im["area"] + d))
        y, x = divmod(i, nx)
        if y % 2:
            x = nx - 1 - x
        c.resetTransform()
        c.scale(2, 2)
        c.centerOn(w * (0.5 + 0.85 * x), h * (0.5 + 0.85 * y))
        self.area.setText(f"Area {i + 1} of {nx * ny}")
        self.nav.update()
