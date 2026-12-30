"""Stage one panel correction without changing the project's annotations."""

import numpy as np
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .canvas import Canvas, path_of
from .editor import button
from .inference import region
from .refinement import simplify
from .storage import validate
from .task import Task


class PromptView(Canvas):
    clicked = Signal(float, float, int)

    def __init__(self, canvas, prompts):
        super().__init__()
        self.prompts = prompts
        self.clicks = ()
        self.original = self.outline = None
        self.compare = True
        for r in canvas.im["regions"]:
            if r["region_attributes"]["type"] == "panel":
                self.original = path_of(r["shape_attributes"])
        self.load(
            dict(regions=[], rotation=canvas.im["rotation"]), canvas.item.pixmap()
        )
        self.setCursor(Qt.CrossCursor if prompts else Qt.OpenHandCursor)

    def mousePressEvent(self, event):
        if not self.prompts or self.space or event.button() == Qt.MiddleButton:
            self.pan = event.position().toPoint()
            self.setFocus()
            return
        q = self.mapToScene(event.position().toPoint())
        if event.button() in (
            Qt.LeftButton,
            Qt.RightButton,
        ) and self.sceneRect().contains(q):
            self.setFocus()
            self.clicked.emit(q.x(), q.y(), int(event.button() == Qt.LeftButton))

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Escape, Qt.Key_Return, Qt.Key_Enter):
            event.ignore()
        else:
            super().keyPressEvent(event)

    def drawForeground(self, p, rect):
        if self.hide_all:
            return
        p.setRenderHint(QPainter.Antialiasing)
        if self.original and self.compare:
            p.setPen(QPen(QColor("#ffd080"), 2 / self.zoom, Qt.DashLine))
            p.drawPath(self.original)
        if self.outline:
            p.setPen(QPen(QColor("#21dcfc"), 2 / self.zoom))
            p.drawPath(self.outline)
            if self.outline.elementCount() < 201:
                for i in range(self.outline.elementCount() - 1):
                    point = self.outline.elementAt(i)
                    p.drawEllipse(
                        QPointF(point.x, point.y), 3 / self.zoom, 3 / self.zoom
                    )
        p.save()
        transform = p.worldTransform()
        p.resetTransform()
        for x, y, positive in self.clicks:
            center = transform.map(QPointF(x, y))
            p.setPen(QPen(Qt.white, 1.5))
            p.setBrush(QColor("#36de98" if positive else "#ff727d"))
            p.drawEllipse(center, 9, 9)
            p.setPen(QPen(QColor("#091322"), 2))
            p.drawLine(center - QPointF(5, 0), center + QPointF(5, 0))
            if positive:
                p.drawLine(center - QPointF(0, 5), center + QPointF(0, 5))
        p.restore()


class PanelDialog(QDialog):
    def __init__(self, parent, canvas, session=None, initial=None):
        super().__init__(parent)
        self.session = session
        self.initial = initial
        self.history = [initial]
        self.future = []
        self.task = None
        self.closing = False
        self.panel = None
        self.setWindowTitle(
            "Refine panel with SAM" if session else "Simplify panel polygon"
        )
        available = self.screen().availableGeometry()
        self.resize(
            min(1460, available.width() - 60), min(890, available.height() - 100)
        )
        layout = QHBoxLayout(self)
        self.view = PromptView(canvas, bool(session))
        layout.addWidget(self.view, 1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setFixedWidth(296)
        controls = QWidget()
        side = QVBoxLayout(controls)
        side.setContentsMargins(4, 0, 4, 0)
        scroll.setWidget(controls)
        layout.addWidget(scroll)
        side.setSpacing(9)

        if session:
            side.addWidget(QLabel("SAM  /  Current image"))
            side.addWidget(
                QLabel(
                    "Left click    +  Include panel\nRight click  −  Exclude background"
                )
            )
            self.status = QLabel()
            side.addWidget(self.status)
            self.choices = []
            for i in range(3):
                b = button(side, "", lambda i=i: self.select(i))
                b.setCheckable(True)
                self.choices.append(b)
            self.view.clicked.connect(self.prompt)
            actions = QHBoxLayout()
            side.addLayout(actions)
            self.back = button(actions, "Undo", self.undo)
            self.next = button(actions, "Redo", self.redo)
            self.reset = button(side, "Reset prompts", self.restart)
            QShortcut("Ctrl+Z", self, activated=self.undo)
            QShortcut("Ctrl+Y", self, activated=self.redo)
        side.addSpacing(10)
        side.addWidget(QLabel("Polygon  /  Live preview"))
        self.mode = QComboBox()
        self.mode.addItems(["Original contour", "Pixel tolerance", "Vertex count"])
        self.mode.setCurrentIndex(1 if session else 0)
        side.addWidget(self.mode)
        self.tolerance = QDoubleSpinBox()
        self.tolerance.setRange(
            0, max(canvas.sceneRect().width(), canvas.sceneRect().height())
        )
        self.tolerance.setSuffix(" px")
        self.tolerance.setValue(max(1, self.tolerance.maximum() * 0.0008))
        self.count = QSpinBox()
        self.count.setRange(3, 1000000)
        self.count.setValue(4)
        self.count.setSuffix(" vertices")
        self.slider = QSlider(Qt.Horizontal)
        self.slider.valueChanged.connect(self.slide)
        for control, signal in [
            (self.tolerance, self.tolerance.valueChanged),
            (self.count, self.count.valueChanged),
            (self.slider, None),
        ]:
            side.addWidget(control)
            if signal is not None:
                signal.connect(self.preview)
        self.mode.currentIndexChanged.connect(self.preview)
        self.summary = QLabel()
        side.addWidget(self.summary)
        if self.view.original:
            compare = QCheckBox("Show original  ·  dashed gold")
            compare.setChecked(True)
            compare.toggled.connect(self.compare)
            side.addWidget(compare)
        side.addStretch()
        side.addWidget(
            QLabel("Wheel to zoom · Middle drag to pan\nHold H to hide overlays")
        )
        button(side, "Fit image", self.view.fit)
        QShortcut("F", self, activated=self.view.fit)
        self.apply = button(side, "Apply panel   ↵", self.accept, True)
        button(side, "Cancel   Esc", self.reject)
        for b in self.findChildren(QPushButton):
            b.setAutoDefault(False)
        if session:
            self.render()
        else:
            shape = next(
                r["shape_attributes"]
                for r in canvas.im["regions"]
                if r["region_attributes"]["type"] == "panel"
            )
            self.points = np.column_stack(
                (shape["all_points_x"], shape["all_points_y"])
            )
            self.preview()

    def showEvent(self, event):
        super().showEvent(event)
        self.view.fit()
        self.view.setFocus()

    def compare(self, on):
        self.view.compare = on
        self.view.viewport().update()

    def slide(self, value):
        if self.mode.currentIndex() == 1:
            self.tolerance.setValue(value / 10)
        else:
            self.count.setValue(value)

    def preview(self):
        mode = self.mode.currentIndex()
        n = len(self.points)
        self.tolerance.setVisible(mode == 1)
        self.count.setVisible(mode == 2)
        self.slider.setVisible(mode != 0)
        self.slider.blockSignals(True)
        self.count.blockSignals(True)
        if n:
            self.count.setMaximum(n)
        self.count.blockSignals(False)
        if mode == 2:
            self.slider.setRange(3, max(3, n))
            self.slider.setValue(self.count.value())
        else:
            self.slider.setRange(0, max(1000, round(self.tolerance.value() * 10)))
            self.slider.setValue(round(self.tolerance.value() * 10))
        self.slider.blockSignals(False)
        result = simplify(
            self.points,
            tolerance=self.tolerance.value() if mode == 1 else 0,
            count=self.count.value() if mode == 2 else None,
        )
        self.panel = region(result, "panel")
        try:
            validate(
                dict(
                    regions=[self.panel],
                    width=self.view.sceneRect().width(),
                    height=self.view.sceneRect().height(),
                )
            )
        except ValueError:
            self.panel = None
        self.view.outline = (
            path_of(self.panel["shape_attributes"]) if self.panel else None
        )
        self.view.viewport().update()
        self.summary.setText(
            f"{n} → {len(result)} vertices"
            if self.panel
            else ("Reduce simplification" if n else "No contour · Try another click")
        )
        self.apply.setEnabled(self.panel is not None and self.task is None)

    def render(self):
        state = self.history[-1]
        self.view.clicks = state.clicks
        self.status.setText(
            f"{len(state.clicks)} prompts  ·  {len(state.candidates)} candidates"
        )
        for i, b in enumerate(self.choices):
            b.setVisible(i < len(state.candidates))
            if i < len(state.candidates):
                b.setText(
                    f"Candidate {i + 1}    ·    score {state.candidates[i].score:.3f}"
                )
                b.setChecked(i == state.selected)
                b.setEnabled(not self.task)
        self.back.setEnabled(not self.task and len(self.history) > 1)
        self.next.setEnabled(not self.task and bool(self.future))
        self.reset.setEnabled(not self.task)
        self.points = (
            state.choice.points if state.choice else np.empty((0, 2), np.int32)
        )
        self.preview()

    def select(self, index):
        state = self.history[-1]
        if state.selected != index:
            self.future.clear()
            state.selected = index
        self.render()
        self.view.setFocus()

    def undo(self):
        if not self.task and len(self.history) > 1:
            self.future.append(self.history.pop())
            self.render()

    def redo(self):
        if not self.task and self.future:
            self.history.append(self.future.pop())
            self.render()

    def restart(self):
        self.initial.selected = 0
        self.history = [self.initial]
        self.future.clear()
        self.render()

    def prompt(self, x, y, label):
        if self.task:
            return
        state = self.history[-1]
        clicks = state.clicks + ((x, y, label),)
        session = self.session

        def predict(report):
            import torch

            with torch.inference_mode():
                return session.predict(clicks, state.choice)

        self.task = Task(predict)
        self.task.finished.connect(self.predicted)
        self.render()
        self.view.clicks = clicks
        self.view.setCursor(Qt.BusyCursor)
        self.status.setText("Updating candidates…")
        self.task.start()

    def predicted(self):
        task, self.task = self.task, None
        result = task.take_result()
        task.deleteLater()
        self.view.setCursor(Qt.CrossCursor)
        if self.closing:
            self.reject()
            return
        if task.error:
            QMessageBox.warning(self, "SAM refinement", task.error)
        else:
            self.future.clear()
            self.history.append(result)
            if len(self.history) > 31:
                self.history.pop(0)
        self.render()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Return, Qt.Key_Enter):
            self.accept()
        else:
            super().keyPressEvent(event)

    def accept(self):
        if self.apply.isEnabled():
            super().accept()

    def reject(self):
        if self.task:
            self.closing = True
            self.status.setText("Closing after this prediction…")
            return
        super().reject()
