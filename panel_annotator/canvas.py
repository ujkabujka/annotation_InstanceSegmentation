"""Interactive geometry stays in image pixels. View changes never edit it."""

from copy import deepcopy
from math import cos, degrees, hypot, sin

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QPolygonF, QTransform
from PySide6.QtWidgets import QGraphicsScene, QGraphicsView

from .inference import region
from .storage import default_rotation, validate

COLORS = {"panel": "#21dcfc", "hole": "#49e6a8", "natural": "#ffb84a"}


def path_of(s):
    path = QPainterPath()
    if s["name"] == "polygon":
        path.addPolygon(
            QPolygonF(
                [QPointF(x, y) for x, y in zip(s["all_points_x"], s["all_points_y"])]
            )
        )
        path.closeSubpath()
    else:
        path.addEllipse(
            QPointF(s["cx"], s["cy"]), s.get("r", s.get("rx")), s.get("r", s.get("ry"))
        )
        if s.get("theta"):
            t = QTransform()
            t.translate(s["cx"], s["cy"])
            t.rotate(degrees(s["theta"]))
            t.translate(-s["cx"], -s["cy"])
            path = t.map(path)
    return path


def shift(shape, dx, dy):
    s = deepcopy(shape)
    if s["name"] == "polygon":
        for axis, d in [("x", dx), ("y", dy)]:
            key = "all_points_" + axis
            s[key] = [a + d for a in s[key]]
    else:
        s["cx"] += dx
        s["cy"] += dy
    return s


def nearby_edge(shape, q, tol):
    points = [
        QPointF(x, y) for x, y in zip(shape["all_points_x"], shape["all_points_y"])
    ]
    nearest = None
    for k, end in enumerate(points):
        a = points[k - 1]
        d = end - a
        length_sq = QPointF.dotProduct(d, d)
        t = QPointF.dotProduct(q - a, d) / length_sq if length_sq else 0
        delta = q - a - d * min(1, max(0, t))
        distance = hypot(delta.x(), delta.y())
        if distance < tol:
            nearest, tol = k, distance
    return nearest


class Canvas(QGraphicsView):
    panel_requested = Signal()
    changed = Signal()
    moved = Signal()
    notice = Signal(str)

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setMouseTracking(True)
        self.setBackgroundBrush(QColor("#0a1016"))
        self.setFocusPolicy(Qt.StrongFocus)
        self.category = "hole"
        self.tool = "Select"
        self.hidden = set()
        self.panel = False
        self.space = False
        self.hide_all = False
        self.loupe = False
        self.cursor_pos = QPointF()
        self.im = None
        self.cancel()
        self.horizontalScrollBar().valueChanged.connect(self.moved)
        self.verticalScrollBar().valueChanged.connect(self.moved)

    def load(self, im, pix):
        self.im = im
        im.setdefault("rotation", default_rotation(pix.size()))
        self.scene().clear()
        self.item = self.scene().addPixmap(pix)
        self.item.setShapeMode(self.item.ShapeMode.BoundingRectShape)
        self.setSceneRect(QRectF(pix.rect()))
        self.shape_cache = {}
        self.index_regions()
        self.history = []
        self.future = []
        self.clip = []
        self.cancel()
        self.fit()

    @property
    def zoom(self):
        t = self.transform()
        return hypot(t.m11(), t.m12())

    def orientation(self):
        return QTransform().rotate(-self.im["rotation"])

    def fit(self):
        self.setTransform(self.orientation())
        self.fitInView(self.sceneRect(), Qt.KeepAspectRatio)
        self.moved.emit()

    def cancel(self):
        self.selected = set()
        self.points = []
        self.pan = None
        self.drag = None
        self.preview = None
        self.viewport().update()

    def set_tool(self, tool):
        self.cancel()
        self.tool = tool
        self.select_panel()
        self.setFocus()

    def select_panel(self):
        if (
            self.panel
            and self.im
            and self.tool == "Select"
            and "panel" not in self.hidden
        ):
            self.selected = {
                i
                for i, r in enumerate(self.im["regions"])
                if r["region_attributes"]["type"] == "panel"
            }
            self.viewport().update()

    def index_regions(self):
        """Shapes are replaced on edit. Reuse only geometry still in this image."""
        geometry = {}
        cells = {}
        large = []
        for index, r in enumerate(self.im["regions"]):
            shape = r["shape_attributes"]
            entry = self.shape_cache.get(id(shape))
            if entry is None:
                path = path_of(shape)
                entry = shape, path, path.boundingRect()
            geometry[id(shape)] = entry
            bounds = entry[2]
            if bounds.width() > 1024 or bounds.height() > 1024:
                large.append(index)
            else:
                for cell in self.cells_in(bounds):
                    cells.setdefault(cell, []).append(index)
        self.shape_cache, self.cells, self.large = geometry, cells, large

    @staticmethod
    def cells_in(rect):
        for y in range(int(rect.top() // 256), int(rect.bottom() // 256) + 1):
            for x in range(int(rect.left() // 256), int(rect.right() // 256) + 1):
                yield x, y

    def commit(self, rs, record=True):
        trial = dict(self.im, regions=rs)
        # Validate in native coordinates, including the rotated ellipse extents.
        trial.update(width=self.sceneRect().width(), height=self.sceneRect().height())
        try:
            validate(trial, require_panel=False)
        except ValueError as e:
            self.notice.emit(str(e))
            self.cancel()
            return
        if record:
            self.history = (self.history + [self.im["regions"]])[-50:]
            self.future.clear()
        self.im.update(regions=rs, approved=False, changes=self.im["changes"] + 1)
        self.index_regions()
        self.cancel()
        self.select_panel()
        self.changed.emit()

    def undo(self, redo=False):
        if self.points:
            return self.notice.emit("Finish or cancel your polygon first.")
        src, dest = (self.future, self.history) if redo else (self.history, self.future)
        if src:
            dest.append(self.im["regions"])
            self.commit(src.pop(), False)

    def visible(self, rect=None):
        regions = self.im["regions"]
        indices = range(len(regions))
        if rect is not None:
            rect = rect.intersected(self.sceneRect())
            if rect.isEmpty():
                return
            if (
                rect.width() * rect.height()
                < self.sceneRect().width() * self.sceneRect().height() / 2
            ):
                candidates = set(self.large)
                for cell in self.cells_in(rect):
                    candidates.update(self.cells.get(cell, ()))
                indices = sorted(candidates)
        for i in indices:
            r = regions[i]
            cat = r["region_attributes"]["type"]
            if cat in self.hidden:
                continue
            _, path, bounds = self.shape_cache[id(r["shape_attributes"])]
            if rect is None or rect.intersects(bounds):
                yield i, cat, path

    def drawForeground(self, p, rect):
        if not self.im or self.hide_all:
            return
        p.setRenderHint(QPainter.Antialiasing)
        scale = self.zoom
        for i, cat, path in self.visible(
            rect.adjusted(-4 / scale, -4 / scale, 4 / scale, 4 / scale)
        ):
            selected = i in self.selected
            p.setPen(
                QPen(
                    QColor("#ffffff" if selected else COLORS.get(cat, "#d79aff")),
                    1.6 / scale,
                )
            )
            p.drawPath(path)
            if selected:
                for j in range(path.elementCount() - 1):
                    pt = path.elementAt(j)
                    p.drawRect(
                        QRectF(pt.x - 3 / scale, pt.y - 3 / scale, 6 / scale, 6 / scale)
                    )
        p.setPen(QPen(QColor("#fff591"), 1.5 / scale))
        if self.points:
            p.drawPolyline(QPolygonF(self.points + [self.cursor_pos]))
        if self.preview:
            p.drawPath(self.preview)
        if self.loupe:
            source = QRectF(
                self.cursor_pos - QPointF(12, 12), self.cursor_pos + QPointF(12, 12)
            )
            target = QRectF(
                self.cursor_pos + QPointF(16 / scale, 16 / scale),
                self.cursor_pos + QPointF(172 / scale, 172 / scale),
            )
            p.drawPixmap(target, self.item.pixmap(), source)
            p.drawRect(target)

    def wheelEvent(self, e):
        pos = e.position().toPoint()
        before = self.mapToScene(pos)
        scale = self.zoom
        factor = (
            min(32, max(0.005, scale * (1.25 if e.angleDelta().y() > 0 else 0.8)))
            / scale
        )
        self.scale(factor, factor)
        self.centerOn(
            self.mapToScene(self.viewport().rect().center())
            + before
            - self.mapToScene(pos)
        )
        self.moved.emit()

    def mousePressEvent(self, e):
        self.setFocus()
        pos = e.position().toPoint()
        q = self.mapToScene(pos)
        if e.button() == Qt.MiddleButton or self.space or self.tool == "Pan":
            self.pan = pos
            return
        if e.button() != Qt.LeftButton or not self.sceneRect().contains(q):
            return
        tol = 6 / self.zoom
        if (
            self.tool in ("Polygon", "Circle", "Ellipse")
            and ("panel" if self.panel else self.category) in self.hidden
        ):
            self.notice.emit("Show the active category before drawing.")
            return
        if self.tool == "Polygon":
            if len(self.points) >= 3 and (self.points[0] - q).manhattanLength() < tol:
                self.complete()
            else:
                self.points.append(q.toPoint().toPointF())
        elif self.tool in ["Circle", "Ellipse"]:
            if not self.panel:
                self.drag = ("draw", q, None, None)
        else:
            area = QRectF(q.x() - tol, q.y() - tol, 2 * tol, 2 * tol)
            hits = list(self.visible(area))
            if not self.panel and not self.hide_all and not e.modifiers():
                # Holes on the boundary retain priority over panel selection.
                if not any(
                    cat != "panel" and path.contains(q) for _, cat, path in hits
                ):
                    for i, cat, _ in hits:
                        if (
                            cat == "panel"
                            and nearby_edge(
                                self.im["regions"][i]["shape_attributes"], q, tol
                            )
                            is not None
                        ):
                            self.panel_requested.emit()
                            return
            for i, cat, path in reversed(hits):
                if (cat == "panel") != self.panel:
                    continue
                s = self.im["regions"][i]["shape_attributes"]
                if i in self.selected and s["name"] == "polygon":
                    for k, (x, y) in enumerate(
                        zip(s["all_points_x"], s["all_points_y"])
                    ):
                        if hypot(q.x() - x, q.y() - y) < tol:
                            if (
                                e.modifiers() & Qt.ShiftModifier
                                and len(s["all_points_x"]) > 3
                            ):
                                v = deepcopy(s)
                                for a in ("all_points_x", "all_points_y"):
                                    v[a].pop(k)
                                self.replace(i, v)
                            else:
                                self.drag = ("vertex", q, i, k)
                            return
                    if e.modifiers() & Qt.ControlModifier:
                        k = nearby_edge(s, q, tol)
                        if k is not None:
                            v = deepcopy(s)
                            v["all_points_x"].insert(k, round(q.x()))
                            v["all_points_y"].insert(k, round(q.y()))
                            self.replace(i, v)
                            return
                if path.contains(q) or (
                    cat == "panel" and nearby_edge(s, q, tol) is not None
                ):
                    if e.modifiers() & Qt.ControlModifier:
                        self.selected.symmetric_difference_update({i})
                    else:
                        self.selected = {i}
                    if e.modifiers() & Qt.AltModifier:
                        self.drag = ("move", q, i, None)
                    elif e.modifiers() & Qt.ShiftModifier and "cx" in s:
                        self.drag = ("resize", QPointF(s["cx"], s["cy"]), i, None)
                    break
            else:
                self.selected.clear()
                if not self.panel:
                    self.drag = ("box", q, None, None)
        self.viewport().update()

    def replace(self, i, s):
        rs = self.im["regions"].copy()
        if rs[i]["shape_attributes"] == s:
            self.preview = self.drag = None
            self.viewport().update()
            return
        rs[i] = dict(rs[i], shape_attributes=s)
        self.commit(rs)

    def shape(self, q):
        action, start, i, k = self.drag
        dx, dy = round(q.x() - start.x()), round(q.y() - start.y())
        if i is not None:
            s = self.im["regions"][i]["shape_attributes"]
            if action == "move":
                return shift(s, dx, dy)
            if action == "vertex":
                v = deepcopy(s)
                v["all_points_x"][k] = round(q.x())
                v["all_points_y"][k] = round(q.y())
                return v
        name = self.tool.lower() if i is None else s["name"]
        v = dict(name=name, cx=round(start.x()), cy=round(start.y()))
        if name == "circle":
            v.update(r=max(1, round(hypot(dx, dy))))
        else:
            theta = s.get("theta", 0) if i is not None else 0
            v.update(
                rx=max(1, round(abs(dx * cos(theta) + dy * sin(theta)))),
                ry=max(1, round(abs(dy * cos(theta) - dx * sin(theta)))),
                theta=theta,
            )
        return v

    def mouseMoveEvent(self, e):
        pos = e.position().toPoint()
        q = self.mapToScene(pos)
        self.cursor_pos = q
        if self.pan is not None:
            delta = self.pan - pos
            self.pan = pos
            for bar, d in [
                (self.horizontalScrollBar(), delta.x()),
                (self.verticalScrollBar(), delta.y()),
            ]:
                bar.setValue(bar.value() + d)
        elif self.drag:
            if self.drag[0] == "box":
                self.preview = QPainterPath()
                self.preview.addRect(QRectF(self.drag[1], q).normalized())
            else:
                self.preview = path_of(self.shape(q))
        if self.points or self.drag or self.loupe:
            self.viewport().update()

    def mouseReleaseEvent(self, e):
        self.pan = None
        if not self.drag or e.button() != Qt.LeftButton:
            return
        q = self.mapToScene(e.position().toPoint())
        action, start, i, _ = self.drag
        if action == "box":
            rect = QRectF(start, q).normalized()
            self.selected = {
                j
                for j, c, p in self.visible(rect)
                if c != "panel" and rect.contains(p.boundingRect())
            }
            self.preview = self.drag = None
            self.viewport().update()
        elif action == "draw":
            self.commit(
                self.im["regions"]
                + [
                    dict(
                        shape_attributes=self.shape(q),
                        region_attributes={"type": self.category},
                    )
                ]
            )
        else:
            self.replace(i, self.shape(q))

    def complete(self):
        if self.points and ("panel" if self.panel else self.category) in self.hidden:
            return self.notice.emit("Show the active category before finishing.")
        if len(self.points) >= 3:
            r = region(
                [(round(p.x()), round(p.y())) for p in self.points],
                "panel" if self.panel else self.category,
            )
            if self.panel:
                self.points.clear()
                self.apply_panel(r)
            else:
                self.commit(self.im["regions"] + [r])

    def apply_panel(self, panel):
        for i, r in enumerate(self.im["regions"]):
            if r["region_attributes"]["type"] == "panel":
                self.replace(i, panel["shape_attributes"])
                return
        self.commit(self.im["regions"] + [panel])

    def copy(self):
        if not self.panel:
            self.clip = [self.im["regions"][i] for i in sorted(self.selected)]

    def paste(self):
        if not self.clip or self.panel or self.points:
            return
        if any(r["region_attributes"]["type"] in self.hidden for r in self.clip):
            self.notice.emit("Show copied categories before pasting.")
            return
        bounds = QRectF()
        for r in self.clip:
            bounds = bounds.united(path_of(r["shape_attributes"]).boundingRect())
        d = self.cursor_pos - bounds.center()
        self.commit(
            self.im["regions"]
            + [
                dict(
                    r,
                    shape_attributes=shift(
                        r["shape_attributes"], round(d.x()), round(d.y())
                    ),
                )
                for r in self.clip
            ]
        )

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Space:
            self.space = True
        elif e.key() == Qt.Key_H:
            self.hide_all = True
        elif e.key() == Qt.Key_Escape:
            self.cancel()
        elif e.key() == Qt.Key_Backspace and self.points:
            self.points.pop()
        elif e.key() == Qt.Key_Delete and self.selected and not self.panel:
            self.commit(
                [r for i, r in enumerate(self.im["regions"]) if i not in self.selected]
            )
        elif e.key() in (Qt.Key_Return, Qt.Key_Enter):
            self.complete()
        else:
            return super().keyPressEvent(e)
        self.viewport().update()

    def keyReleaseEvent(self, e):
        if e.key() == Qt.Key_Space:
            self.space = False
        if e.key() == Qt.Key_H:
            self.hide_all = False
        self.viewport().update()
