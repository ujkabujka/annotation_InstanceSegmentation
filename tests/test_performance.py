import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
import pytest
from PySide6.QtCore import QRectF
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QApplication

from panel_annotator import inference as ai
from panel_annotator import storage
from panel_annotator.canvas import Canvas


@pytest.mark.parametrize(
    "height,width", [(380, 320), (512, 512), (800, 1100), (2300, 1660)]
)
def test_streaming_reconstruction_matches_full_buffer(height, width):
    rgb = np.random.default_rng(21).integers(0, 256, (height, width, 3), dtype=np.uint8)
    panel = np.array(
        [[34, 27], [width - 20, 31], [width - 20, height - 8], [34, height - 8]],
        np.int32,
    )
    edge = np.hanning(512).astype(np.float32)
    window = np.maximum(0.01, np.outer(edge, edge))
    reference = np.zeros((height, width), np.float32)
    weights = np.zeros_like(reference)

    def predict(tile):
        return tile[:, :, 0].astype(np.float32) / 510 + tile[0, 0, 1] / 510.0

    for x, y, h, w, tile in ai.tiles(rgb, panel):
        reference[y : y + h, x : x + w] += predict(tile)[:h, :w] * window[:h, :w]
        weights[y : y + h, x : x + w] += window[:h, :w]
    np.divide(reference, weights, out=reference, where=weights > 0)
    assert np.array_equal(ai.reconstruct(rgb, panel, predict), reference)
    assert np.array_equal(
        ai.reconstruct(rgb, panel, predict, threshold=0.5), reference >= 0.5
    )


def test_spatial_index_and_undo():
    app = QApplication.instance() or QApplication([])
    canvas = Canvas()
    panel = ai.region([(1, 1), (1999, 1), (1999, 1999), (1, 1999)], "panel")
    shape = dict(name="circle", cx=256, cy=256, r=10)
    circle = dict(shape_attributes=shape, region_attributes={"type": "hole"})
    canvas.load(dict(regions=[panel, circle], changes=0), QPixmap(2000, 2000))
    area = QRectF(249, 248, 14, 16)
    assert [i for i, _, _ in canvas.visible(area)] == [0, 1]
    path = canvas.shape_cache[id(panel["shape_attributes"])][1]
    canvas.replace(1, dict(shape, cx=1010))
    assert [i for i, _, _ in canvas.visible(area)] == [0]
    assert canvas.shape_cache[id(panel["shape_attributes"])][1] is path
    canvas.undo()
    assert [i for i, _, _ in canvas.visible(area)] == [0, 1]
    canvas.hidden.add("hole")
    assert [i for i, _, _ in canvas.visible(area)] == [0]
    canvas.close()
    app.processEvents()


def test_cached_save_and_failed_replace(tmp_path, monkeypatch):
    path = tmp_path / "project.json"
    cache = {}
    project = dict(
        index=0, name="Ü", images=[dict(regions=[], changes=0) for _ in range(3)]
    )
    storage.dump(path, project, cache)
    project["index"] = 1
    project["images"][1]["approved"] = True
    storage.dump(path, project, cache)
    assert storage.read(path) == project

    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(storage.os, "replace", fail)
    project["images"][1]["approved"] = False
    with pytest.raises(OSError):
        storage.dump(path, project, cache)
    assert storage.read(path)["images"][1]["approved"]
    assert list(tmp_path.iterdir()) == [path]


def test_thumbnail_cache_follows_original_file(tmp_path):
    from panel_annotator.editor import ThumbnailLoader

    image = QImage(320, 240, QImage.Format_RGB32)
    image.fill(0)
    path = tmp_path / "landscape.png"
    assert image.save(str(path))
    size = path.stat().st_size
    thumb, angle = ThumbnailLoader.decode(path, 1, size)
    assert angle == 270 and thumb.width() == 80
    assert ThumbnailLoader.decode(path, 1, size)[0] is thumb
    assert ThumbnailLoader.decode(path, 2, size)[0] is not thumb
