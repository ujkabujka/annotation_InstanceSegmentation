"""Reproducible offscreen editor benchmark. Run with python -m tools.benchmark_editor."""

import os
import tempfile
from copy import deepcopy
from pathlib import Path
from statistics import median
from time import perf_counter

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QImage, QPainter, QPixmap
from PySide6.QtWidgets import QApplication

from panel_annotator.canvas import Canvas
from panel_annotator.inference import region
from panel_annotator.storage import dump


def measure(label, fn, count):
    fn()
    timings = []
    for _ in range(count):
        start = perf_counter()
        fn()
        timings.append(1000 * (perf_counter() - start))
    print(f"{label}: {median(timings):.2f} ms", flush=True)


def main():
    app = QApplication([])
    canvas = Canvas()
    pix = QPixmap(10000, 8000)
    pix.fill(Qt.gray)
    regions = [region([(0, 0), (9999, 0), (9999, 7999), (0, 7999)], "panel")]
    for i in range(800):
        x, y = 100 + (i % 40) * 245, 100 + (i // 40) * 390
        regions.append(
            region(
                [
                    (x + dx, y + dy)
                    for dx, dy in [
                        (0, -6),
                        (4, -4),
                        (6, 0),
                        (4, 4),
                        (0, 6),
                        (-4, 4),
                        (-6, 0),
                        (-4, -4),
                    ]
                ],
                "hole",
            )
        )
    images = [
        dict(
            filename=f"{i}.jpg",
            regions=deepcopy(regions),
            changes=0,
            approved=False,
            width=10000,
            height=8000,
        )
        for i in range(40)
    ]
    canvas.load(images[0], pix)
    canvas.setTransform(canvas.orientation())
    canvas.scale(2, 2)
    target = QImage(1200, 800, QImage.Format_RGB32)

    def paint():
        painter = QPainter(target)
        painter.scale(2, 2)
        canvas.drawForeground(painter, QRectF(0, 0, 600, 400))
        painter.end()

    measure("Zoomed overlay", paint, 40)

    def edit():
        shape = deepcopy(canvas.im["regions"][1]["shape_attributes"])
        shape["all_points_x"][0] = 201 - shape["all_points_x"][0]
        canvas.replace(1, shape)

    measure("Vertex edit without save", edit, 10)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "project.json"
        cache = {}
        measure(
            "40-image atomic save",
            lambda: dump(path, dict(index=0, images=images), cache),
            5,
        )
        print(f"Snapshot: {path.stat().st_size / 1e6:.2f} MB")
    app.quit()


if __name__ == "__main__":
    main()
