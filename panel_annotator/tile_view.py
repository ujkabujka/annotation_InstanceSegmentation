"""A bounded, read-only view of the original image during hole inference."""

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Slot
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF, QTransform
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget

PENDING = "#d6e1ed"
ACTIVE = "#ffbe47"
DONE = "#49e6a8"


class TileView(QWidget):
    def __init__(self):
        super().__init__()
        self.plan = None
        self.image = QImage()
        self.done = 0
        self.active = False
        self.grid = True
        self.setMinimumSize(380, 240)

    def sizeHint(self):
        return QSize(710, 475)

    def set_plan(self, plan):
        self.plan, self.done, self.active = plan, 0, False
        if plan is None:
            self.image = QImage()
        else:
            rgb = plan.preview
            self.image = QImage(
                rgb.data,
                rgb.shape[1],
                rgb.shape[0],
                rgb.strides[0],
                QImage.Format_RGB888,
            ).copy()
        self.update()

    def transform(self):
        plan = self.plan
        w, h = plan.width, plan.height
        if plan.rotation % 180:
            w, h = h, w
        scale = min((self.width() - 14) / w, (self.height() - 14) / h)
        return (
            QTransform()
            .translate(self.width() / 2, self.height() / 2)
            .rotate(-plan.rotation)
            .scale(scale, scale)
            .translate(-plan.width / 2, -plan.height / 2)
        )

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#091116"))
        plan = self.plan
        if plan is None:
            return
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.setTransform(self.transform())
        p.drawImage(QRectF(0, 0, plan.width, plan.height), self.image)
        if not self.grid:
            return
        p.setBrush(Qt.NoBrush)
        pen = QPen(QColor("#21dcfc"), 2)
        pen.setCosmetic(True)
        p.setPen(pen)
        p.drawPolygon(QPolygonF([QPointF(*xy) for xy in plan.panel]))
        for start, end, color, opacity, width, style in (
            (self.done, len(plan.rectangles), PENDING, 0, 1, Qt.DashLine),
            (0, self.done, DONE, 44, 1, Qt.SolidLine),
            (self.done, self.done + int(self.active), ACTIVE, 85, 3, Qt.SolidLine),
        ):
            pen = QPen(QColor(color), width, style)
            pen.setCosmetic(True)
            p.setPen(pen)
            fill = QColor(color)
            fill.setAlpha(opacity)
            p.setBrush(fill)
            for rect in plan.rectangles[start:end]:
                p.drawRect(QRectF(*rect))


class TilePreview(QWidget):
    def __init__(self):
        super().__init__()
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        top = QHBoxLayout()
        self.name = QLabel()
        self.name.setTextFormat(Qt.PlainText)
        self.count = QLabel()
        top.addWidget(self.name, 1)
        top.addWidget(self.count)
        box.addLayout(top)
        self.view = TileView()
        box.addWidget(self.view, 1)
        legend = QHBoxLayout()
        box.addLayout(legend)
        self.toggle = QCheckBox("Show tiles")
        self.toggle.setChecked(True)
        self.toggle.toggled.connect(self.show_grid)
        legend.addWidget(self.toggle)
        legend.addStretch()
        for text, color in (
            ("Pending", PENDING),
            ("Processing", ACTIVE),
            ("Completed", DONE),
        ):
            label = QLabel("■  " + text)
            label.setStyleSheet(f"color: {color}; padding-left: 12px")
            legend.addWidget(label)

    @Slot(bool)
    def show_grid(self, enabled):
        self.view.grid = enabled
        self.view.update()

    def set_plan(self, plan):
        self.view.set_plan(plan)
        self.name.setText(
            self.fontMetrics().elidedText(plan.filename, Qt.ElideMiddle, 390)
            if plan
            else ""
        )
        self.name.setToolTip(plan.filename if plan else "")
        self.set_status(0, False)

    def set_status(self, done, active):
        self.view.done = done
        self.view.active = active
        plan = self.view.plan
        self.count.setText(
            f"{done} / {len(plan.rectangles)} tiles completed  ·  {done / len(plan.rectangles):.0%}"
            if plan
            else ""
        )
        self.view.update()
