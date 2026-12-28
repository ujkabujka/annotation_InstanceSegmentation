import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
import pytest
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from panel_annotator import inference as ai
from panel_annotator import storage as db
from panel_annotator.__main__ import NewProject, Window


@pytest.fixture(scope="session")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def dirs(tmp_path, app):
    local, common, src = [tmp_path / k for k in ("local", "share", "images")]
    common.mkdir()
    src.mkdir()
    pic = QImage(840, 700, QImage.Format_RGB32)
    pic.fill(Qt.gray)
    assert pic.save(str(src / "panel.png"))
    return local, common, src


def test_setup(dirs):
    local, root, src = dirs
    assert db.setup(root) == []
    model = root / "Models/Holes/Semantic/UNet/u.pth"
    model.write_bytes(b"example")
    (root / "Configuration").rmdir()
    assert db.setup(root) == [("Holes/Semantic/UNet", model)]
    assert (root / "Configuration").is_dir()
    assert (
        db.import_model(model, "Holes/Semantic/UNet", local).read_bytes() == b"example"
    )
    with pytest.raises(FileExistsError):
        db.import_model(model, "Holes/Semantic/UNet", local)
    assert model.read_bytes() == b"example"
    root.rename(root.with_name("missing"))
    with pytest.raises(OSError):
        db.setup(root)
    assert not root.exists()


@pytest.mark.parametrize(
    "bad", [".", "..", "con", "a/b", "a:b", "test.", "nul.png", " "]
)
def test_windows_names(bad):
    with pytest.raises(ValueError):
        db.check_name(bad)


PANEL = ai.region([(20, 20), (810, 20), (810, 680), (20, 680)], "panel")


def test_project(dirs):
    local, root, src = dirs
    db.setup(root)
    folder = db.create(local, root, "A", src, {"mode": "Manual"})
    with pytest.raises(ValueError):
        db.create(local / "other", root, "A", src, {})
    data = db.read(folder / "project.json")
    im = data["images"][0]
    im["regions"].append(PANEL)
    with pytest.raises(ValueError):
        db.publish(folder, root, data)
    im["approved"] = True
    db.publish(folder, root, data)
    dest = root / "Projects/A"
    assert db.read(dest / db.read(dest / "current.json")["annotations"]) == db.via(data)
    db.publish(folder, root, data)
    assert len(list((dest / "revisions").iterdir())) == 2
    (dest / "images/panel.png").write_bytes(b"corrupt")
    with pytest.raises(IOError):
        db.publish(folder, root, data)


def test_reconstruction():
    rgb = np.zeros((800, 1100, 3), np.uint8)
    rgb[320:650, 350:680, 0] = 255
    rgb[50:60, 50:62, 0] = 255
    panel = np.array([[40, 40], [1090, 40], [1090, 790], [40, 790]], np.int32)
    pred = ai.reconstruct(rgb, panel, lambda tile: tile[:, :, 0] / 255.0)
    assert np.allclose(pred, rgb[:, :, 0] / 255.0)
    assert len(list(ai.contours((pred >= 0.5).astype("uint8"), panel))) == 2


def wait(win, app):
    import time

    end = time.monotonic() + 15
    app.processEvents()
    while win.task:
        assert time.monotonic() < end
        QTest.qWait(20)


def test_gui(dirs, app, monkeypatch):
    local, root, src = dirs
    monkeypatch.setattr(ai, "hardware", lambda: ("CPU", ["vit_b"]))
    win = Window(local)
    win.show()
    wait(win, app)
    monkeypatch.setattr(win, "catalog", lambda: None)
    win.refresh(root)
    wait(win, app)
    assert win.common == root and db.read(win.config)["root"] == str(root)
    d = NewProject(win)
    d.name.setText("Trial")
    d.source.setText(str(src))
    d.confirm()
    folder = db.create(local, None, "Trial", src, d.opts)
    win.manager()
    win.open_selected()
    app.processEvents()
    ed = win.centralWidget()
    c = ed.c
    ed.edit_panel.setChecked(True)

    def pos(x, y):
        return c.mapFromScene(QPointF(x, y))

    for x, y in [(40, 40), (800, 40), (790, 660), (50, 650)]:
        QTest.mouseClick(c.viewport(), Qt.LeftButton, pos=pos(x, y))
    QTest.keyClick(c, Qt.Key_Return)
    assert ai.panel_of(c.im) is not None
    ed.tool("Circle")
    QTest.mousePress(c.viewport(), Qt.LeftButton, pos=pos(200, 220))
    QTest.mouseRelease(c.viewport(), Qt.LeftButton, pos=pos(220, 220))
    assert c.im["regions"][1]["shape_attributes"]["name"] == "circle"
    ed.tool("Select")
    QTest.mouseClick(c.viewport(), Qt.LeftButton, pos=pos(200, 220))
    c.copy()
    c.cursor_pos = QPointF(400, 420)
    c.paste()
    assert len(c.im["regions"]) == 3
    c.undo()
    assert len(c.im["regions"]) == 2
    ed.guide()
    ed.step(1)
    ed.approve()
    assert db.read(folder / "project.json")["images"][0]["approved"]
    ed.leave()
    win.close()


def test_reference_model(dirs):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(2)
    local, root, src = dirs
    path = local / "ref.pth"
    local.mkdir()
    model = ai.unet()
    for p in model.parameters():
        p.data.zero_()
    torch.save(model.state_dict(), path)
    folder = db.create(
        local, None, "AI", src, dict(mode="Semantic", threshold=0.6, model=str(path))
    )
    data = db.read(folder / "project.json")
    im = data["images"][0]
    im["regions"] = [PANEL]
    ai.run(folder, data, print, "cpu")
    assert im["processed"] and im["regions"] == [PANEL]


def test_cached_models(dirs):
    local, root, src = dirs
    db.setup(root)
    panel = root / "Models/Panel/SAM/vit_b/panel.pth"
    hole = root / "Models/Holes/Semantic/UNet/u.pth"
    panel.write_bytes(b"abc")
    hole.write_bytes(b"def")
    opts = {"mode": "Semantic", "model": str(hole), "sam": ["vit_b", str(panel)]}
    db.cache_project_models(local, root, opts)
    root.rename(root.with_name("disconnected"))
    assert len(list(db.models(local))) == 2
    from pathlib import Path

    assert Path(opts["sam"][1]).read_bytes() == b"abc"
    assert Path(opts["model"]).read_bytes() == b"def"


def test_sam_and_instance_smoke():
    torch = pytest.importorskip("torch")
    sam = pytest.importorskip("segment_anything")
    from torchvision.models.detection import maskrcnn_resnet50_fpn

    torch.set_num_threads(3)
    rgb = np.zeros((512, 512, 3), np.uint8)
    with torch.inference_mode():
        predictor = sam.SamPredictor(sam.sam_model_registry["vit_b"]().eval())
        result = ai.sam_polygon(predictor, rgb)
        assert result is None or result["region_attributes"]["type"] == "panel"
        del predictor
        model = maskrcnn_resnet50_fpn(
            weights=None,
            weights_backbone=None,
            num_classes=2,
            min_size=512,
            max_size=512,
        ).eval()
        panel = np.array([[10, 10], [490, 10], [490, 490], [10, 490]], np.int32)
        rs = ai.instance_regions(
            rgb,
            panel,
            model,
            lambda a: torch.from_numpy(a).permute(2, 0, 1).float(),
            0.95,
        )
        assert all(r["region_attributes"]["type"] == "hole" for r in rs)


def test_legacy_via():
    from panel_annotator.canvas import path_of

    p = {
        "images": [{"filename": "a.jpg", "size": 9, "regions": []}],
        "categories": ["hole", "natural"],
    }
    data = {
        "a.jpg9": {
            "regions": [
                {
                    "shape_attributes": {
                        "name": "rect",
                        "x": 20,
                        "y": 10,
                        "width": 30,
                        "height": 40,
                    },
                    "region_attributes": {"type": "3"},
                },
                {
                    "shape_attributes": {
                        "name": "ellipse",
                        "cx": 30,
                        "cy": 25,
                        "rx": 7,
                        "ry": 3,
                        "theta": 0.25,
                    },
                    "region_attributes": {"type": "1"},
                },
            ]
        }
    }
    assert db.import_via(data, p) == 1
    a, b = db.via(p)["a.jpg9"]["regions"]
    assert a["shape_attributes"]["name"] == "polygon"
    assert (
        b["shape_attributes"]["theta"] == 0.25
        and not path_of(b["shape_attributes"]).isEmpty()
    )
    with pytest.raises(ValueError):
        db.import_via(data, p)


def test_existing_panel_never_triggers_inference(dirs, app):
    from panel_annotator.editor import Editor

    local, root, src = dirs
    folder = db.create(local, None, "Manual", src, {"mode": "Manual"})
    p = db.read(folder / "project.json")
    p["options"]["mode"] = "Semantic"
    ed = Editor(folder, p)
    calls = []
    ed.process.connect(lambda: calls.append(True))
    ed.edit_panel.setChecked(True)
    ed.c.commit([PANEL])
    assert calls == [True]
    ed.edit_panel.setChecked(True)
    ed.c.commit([PANEL])
    assert calls == [True]
    ed.close()


def test_structure_conflict_is_non_destructive(dirs):
    _, root, _ = dirs
    conflict = root / "Models"
    conflict.write_bytes(b"existing file")
    with pytest.raises(OSError):
        db.setup(root)
    assert conflict.read_bytes() == b"existing file"


def test_two_images_keep_tool_but_reset_clipboard(dirs, app):
    from panel_annotator.editor import Editor

    local, _, src = dirs
    (src / "second.png").write_bytes((src / "panel.png").read_bytes())
    folder = db.create(local, None, "Two", src, {"mode": "Manual"})
    p = db.read(folder / "project.json")
    ed = Editor(folder, p)
    ed.cat.setCurrentText("natural")
    ed.tool("Ellipse")
    ed.c.clip = [PANEL]
    ed.images.setCurrentRow(1)
    assert ed.c.tool == "Ellipse" and ed.c.category == "natural"
    assert ed.c.clip == []
    ed.close()


def test_panel_only_without_hole_checkpoint(dirs, app):
    import hashlib

    from PySide6.QtWidgets import QWidget

    torch = pytest.importorskip("torch")
    sam = pytest.importorskip("segment_anything")
    torch.set_num_threads(3)
    local, root, src = dirs
    db.setup(root)
    model = root / "Models/Panel/SAM/vit_b/test.pth"
    torch.save(sam.sam_model_registry["vit_b"]().state_dict(), model)
    parent = QWidget()
    parent.home = local
    parent.common = root
    parent.available = db.setup(root)
    parent.sizes = ["vit_b"]
    parent.hw = "CPU"
    dialog = NewProject(parent)
    dialog.name.setText("Panel")
    dialog.source.setText(str(src))
    dialog.mode.setCurrentText("Panel only")
    assert dialog.sam.isEnabled() and not dialog.hole.isEnabled()
    assert not dialog.threshold.isEnabled()
    dialog.confirm()
    assert dialog.opts["model"] is None
    folder = db.create(local, root, "Panel", src, dialog.opts)
    root.rename(root.with_name("offline"))
    project = db.read(folder / "project.json")
    progress = []
    ai.run(folder, project, progress.append, "cpu")
    assert progress == ["Panel detection   1 / 1"]
    assert db.read(folder / "project.json")["images"][0]["attempted"]
    assert (
        db.digest(src / "panel.png")
        == hashlib.sha256((src / "panel.png").read_bytes()).hexdigest()
    )
