import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
import pytest
from PySide6.QtCore import QPointF
from PySide6.QtWidgets import QApplication

from panel_annotator import inference as ai
from panel_annotator.__main__ import InferenceDialog


@pytest.mark.parametrize("height,width", [(220, 380), (512, 512), (1400, 1760)])
def test_preview_matches_real_crops_and_padding(height, width):
    rgb = np.zeros((height, width, 3), np.uint8)
    panel = np.array(
        [[4, 12], [width - 20, 20], [width - 17, height - 8], [30, height - 3]],
        np.int32,
    )
    plans = []
    control = ai.JobControl(print, plans.append)
    control.preview({"filename": "Panel.jpg", "rotation": 90}, rgb, panel)
    plan = plans[0]
    assert plan.rotation == 90
    assert max(plan.preview.shape[:2]) <= 1024
    assert not np.shares_memory(plan.preview, rgb)
    crops = []
    for x, y, h, w, tile in ai.tiles(rgb, panel):
        assert tile.shape == (512, 512, 3)
        assert x + w <= width and y + h <= height
        crops.append((x, y, w, h))
    assert tuple(crops) == plan.rectangles
    if height < 512:
        assert crops == [(0, 0, width, height)]


def test_failed_prediction_does_not_complete_tile():
    events = []
    rgb = np.zeros((512, 895, 3), np.uint8)
    panel = np.array([[0, 0], [894, 0], [894, 511], [0, 511]], np.int32)

    def bad(_):
        raise ValueError("prediction failed")

    with pytest.raises(ValueError, match="prediction failed"):
        ai.reconstruct(rgb, panel, bad, progress=lambda *event: events.append(event))
    assert events == [(0, True)]


@pytest.mark.parametrize("mode", ["Semantic", "Instance"])
def test_tile_updates_in_real_onnx_job(tmp_path, mode):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from examples.make_onnx_demo import make_graph
    from panel_annotator import packages, storage

    list(storage.models(tmp_path))
    model = tmp_path / "tiles.onnx"
    model.write_bytes(make_graph(mode == "Instance").SerializeToString())
    source = packages.create(tmp_path, mode, "Test", "", model, {})
    root = packages.snapshot(tmp_path, mode, source)
    packages.test_model(tmp_path, mode, root, "cpu")
    folder = tmp_path / "Projects" / "demo"
    images = [
        dict(
            filename="first.png",
            rotation=270,
            regions=[ai.region([(0, 0), (895, 0), (895, 511), (0, 511)], "panel")],
        ),
        dict(
            filename="next.png",
            rotation=0,
            regions=[ai.region([(0, 0), (511, 0), (511, 511), (0, 511)], "panel")],
        ),
    ]
    import cv2

    (folder / "images").mkdir(parents=True)
    for im, width in zip(images, (896, 512)):
        pixels = np.zeros((512, width, 3), np.uint8)
        path = folder / "images" / im["filename"]
        assert cv2.imwrite(str(path), pixels)
        im.update(size=path.stat().st_size, width=width, height=512, processed=False)
    events = []
    control = ai.JobControl(
        lambda _: None,
        lambda plan: events.append(plan.filename if plan else None),
        lambda *tile: events.append(tile),
    )
    project = dict(
        images=images,
        options=dict(model=str(root / "config.json"), mode=mode, threshold=0.5),
    )
    ai.run(folder, project, control, "cpu")
    assert events == [
        None,
        "first.png",
        (0, True),
        (1, False),
        (1, True),
        (2, False),
        None,
        "next.png",
        (0, True),
        (1, False),
    ]
    assert all(im["processed"] for im in images)


def test_progress_dialog_rotations_and_toggle():
    app = QApplication.instance() or QApplication([])
    ctrl = ai.JobControl(print)
    dialog = InferenceDialog(None, "Processing", ctrl)
    dialog.show()
    ctrl.show_plan = dialog.show_plan
    panel = np.array([[0, 0], [895, 0], [895, 511], [0, 511]], np.int32)
    for angle in (0, 90, 180, 270):
        ctrl.preview(
            dict(filename="Test.png", rotation=angle),
            np.zeros((512, 896, 3), np.uint8),
            panel,
        )
        app.processEvents()
        view = dialog.preview.view
        assert view.done == 0 and not view.active
        transform = view.transform()
        center = transform.map(QPointF(448, 256))
        assert center.x() == pytest.approx(view.width() / 2)
        assert center.y() == pytest.approx(view.height() / 2)
        origin = transform.map(QPointF(0, 0))
        assert (origin.x() < center.x()) == (angle in (0, 90))
        assert (origin.y() < center.y()) == (angle in (0, 270))
        dialog.tile_status(1, True)
        assert view.done == 1 and view.active
        assert dialog.progress.value() == 1 and dialog.progress.maximum() == 2
        assert not dialog.grab().isNull()
    dialog.preview.toggle.click()
    assert not view.grid
    dialog.show_plan(None)
    assert view.image.isNull() and dialog.progress.maximum() == 0
    dialog.hide()
    app.processEvents()
