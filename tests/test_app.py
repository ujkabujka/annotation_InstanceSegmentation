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
        from panel_annotator.refinement import PanelSession

        session = PanelSession(
            predictor, rgb, np.array([[10, 10], [490, 10], [490, 490], [10, 490]])
        )
        first = session.predict()
        updated = session.predict(((120, 180, 1), (4, 3, 0)), first.choice)
        assert len(updated.candidates) <= 3
        assert all(c.logits.shape == (1, 256, 256) for c in updated.candidates)
        del session, predictor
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


def test_setup_gate_and_sam_override(dirs, app, monkeypatch):
    from PySide6.QtGui import QDesktopServices

    from panel_annotator.__main__ import RunModel

    local, root, src = dirs
    monkeypatch.setattr(ai, "hardware", lambda: ("CPU", ["vit_b"]))
    win = Window(local)
    wait(win, app)
    assert not win.create_button.isEnabled() and not win.table.isEnabled()
    monkeypatch.setattr(win, "catalog", lambda: None)
    win.refresh(root)
    wait(win, app)
    assert win.create_button.isEnabled() and str(root) in win.connection.text()
    opened = []
    monkeypatch.setattr(
        QDesktopServices,
        "openUrl",
        lambda url: opened.append(url.toLocalFile()) or True,
    )
    win.connection.linkActivated.emit("folder")
    assert opened == [root.as_posix()]
    path = root / "Models/Panel/SAM/vit_h/only.pth"
    path.write_bytes(b"placeholder")

    def inspect(d):
        d.mode.setCurrentText("Panel only")
        assert d.sam.currentData() == ["vit_h", str(path)]
        return 0

    monkeypatch.setattr(NewProject, "exec", inspect)
    win.new()
    wait(win, app)
    win.sizes = []
    assert NewProject(win).sam.count() == 1
    (src / "second.png").write_bytes((src / "panel.png").read_bytes())
    folder = db.create(local, root, "Trial", src, dict(mode="Manual"))
    win.editor(folder)
    app.processEvents()

    def accept(d):
        assert d.model.currentData()["sam"] == ["vit_h", str(path)]
        return 1

    monkeypatch.setattr(RunModel, "exec", accept)

    def fake_run(folder, p, report, device, *, checkpoint):
        assert not checkpoint
        p["images"][0]["regions"].append(PANEL)

    monkeypatch.setattr(ai, "run", fake_run)
    win.centralWidget().p["images"][1]["regions"] = [PANEL]
    win.centralWidget().ask_model("panel")
    wait(win, app)
    assert win.centralWidget().c.im["regions"] == [PANEL]
    (root / "Models/Holes/Semantic/UNet/test.pth").write_bytes(b"sample")

    def whole(d):
        assert d.model.currentData()["mode"] == "Semantic"
        d.scope.setCurrentIndex(1)
        return 1

    def holes(folder, p, report, device, *, checkpoint):
        assert p["options"]["mode"] == "Semantic" and not checkpoint
        assert len(p["images"]) == 2
        for im in p["images"]:
            assert im["regions"] == [PANEL]
            im.update(processed=True, pending_holes=False)
            im["regions"].append(ai.region([(50, 50), (60, 50), (60, 60)], "hole"))

    monkeypatch.setattr(RunModel, "exec", whole)
    monkeypatch.setattr(ai, "run", holes)
    win.centralWidget().ask_model("holes")
    wait(win, app)
    assert all(len(im["regions"]) == 2 for im in win.centralWidget().p["images"])
    win.close()


def test_rotation_draft_and_save_failure(dirs, app, monkeypatch):
    from panel_annotator.editor import Editor

    local, root, src = dirs
    QImage(400, 600, QImage.Format_RGB32).save(str(src / "second.png"))
    folder = db.create(local, None, "Local", src, dict(mode="Manual"))
    p = db.read(folder / "project.json")
    ed = Editor(folder, p)
    ed.show()
    app.processEvents()
    c = ed.c
    assert c.im["rotation"] == 270 and c.transform().m12() > 0
    ed.edit_panel.setChecked(True)
    c.commit([PANEL])
    ed.edit_panel.setChecked(True)
    c.commit([PANEL])
    assert ed.edit_panel.isChecked()
    ed.edit_panel.setChecked(False)
    for angle in (0, 90, 180, 270, 0, 90):
        ed.rotate_left()
        assert c.im["rotation"] == angle and c.zoom > 0
        ed.guide()
        assert c.zoom == pytest.approx(2)
    assert db.read(folder / "project.json")["images"][0]["rotation"] == 90
    assert c.im["regions"] == [PANEL]
    ed.tool("Polygon")
    ed.checks["hole"].setChecked(False)
    QTest.mouseClick(c.viewport(), Qt.LeftButton, pos=c.viewport().rect().center())
    assert not c.points
    ed.tool("Polygon")
    assert ed.checks["hole"].isChecked()
    c.points = [QPointF(50, 50), QPointF(90, 50), QPointF(90, 90)]
    ed.tool("Circle")
    ed.images.setCurrentRow(1)
    assert ed.index == 0 and len(c.points) == 3 and c.tool == "Polygon"
    c.cancel()

    def fail(*args):
        raise OSError("disk full")

    with monkeypatch.context() as m:
        m.setattr("panel_annotator.editor.dump", fail)
        ed.approve()
        assert not c.im["approved"] and "UNSAVED" in ed.info.text()
        ed.images.setCurrentRow(1)
        assert ed.index == 0 and not ed.ready()
    ed.images.setCurrentRow(1)
    assert c.im["rotation"] == 0
    ed.images.setCurrentRow(0)
    assert c.im["rotation"] == 90 and not ed.unsaved
    c.im["regions"].append(
        dict(
            shape_attributes=dict(
                name="ellipse", cx=100, cy=100, rx=10, ry=4, theta=np.pi / 2
            ),
            region_attributes={"type": "hole"},
        )
    )
    c.drag = ("resize", QPointF(100, 100), 1, None)
    shape = c.shape(QPointF(110, 120))
    assert (shape["rx"], shape["ry"], shape["theta"]) == (20, 10, np.pi / 2)
    ed.close()


def test_staged_replacement_and_pending(dirs, monkeypatch):
    local, root, src = dirs
    (src / "second.png").write_bytes((src / "panel.png").read_bytes())
    folder = db.create(
        local, None, "Project", src, dict(mode="Semantic", threshold=0.5)
    )
    file = folder / "project.json"
    p = db.read(file)
    hole = ai.region([(80, 80), (90, 80), (85, 90)], "hole")
    for im in p["images"]:
        im["regions"] = [PANEL, hole]
        with pytest.raises(ValueError, match="incomplete"):
            db.reviewable(im)
        im.update(processed=True, pending_holes=False)
    db.dump(file, p)
    opts = dict(mode="Semantic", model="test", threshold=0.7)

    def fail(folder, stage, *args, **kwargs):
        assert stage["images"][0]["regions"] == [PANEL]
        stage["images"][0].update(processed=True, pending_holes=False)
        raise RuntimeError("inference failed")

    monkeypatch.setattr(ai, "run", fail)
    with pytest.raises(RuntimeError):
        ai.run_selected(folder, p, print, opts, [0, 1])
    assert db.read(file) == p and p["images"][0]["regions"] == [PANEL, hole]
    monkeypatch.setattr(ai, "run", lambda *args, **kwargs: None)
    assert "retained" in ai.run_selected(folder, p, print, dict(mode="Panel only"), [0])
    assert db.read(file) == p

    def success(folder, stage, *args, **kwargs):
        for im in stage["images"]:
            im.update(processed=True, pending_holes=False)

    monkeypatch.setattr(ai, "run", success)
    ai.run_selected(folder, p, print, opts, [1])
    updated = db.read(file)
    assert updated["images"][0] == p["images"][0]
    assert updated["images"][1]["regions"] == [PANEL]
    assert db.read(folder / "before-inference.json") == p


def test_original_and_import_guards(dirs):
    local, root, src = dirs
    db.setup(root)
    root.rename(root.with_name("gone"))
    folder = db.create(local, root, "Test", src, dict(mode="Manual"))
    p = db.read(folder / "project.json")
    assert p["provisional"]
    im = p["images"][0]
    for shape in [
        dict(name="circle", cx=10, cy=10),
        dict(name="ellipse", cx=10, cy=10, rx=1, ry=20, theta=1.57),
        dict(name="polygon", all_points_x=[1, 2, 3], all_points_y=[2, 3]),
    ]:
        record = dict(
            regions=[
                PANEL,
                dict(shape_attributes=shape, region_attributes={"type": "hole"}),
            ]
        )
        with pytest.raises(ValueError):
            db.import_via({im["filename"] + str(im["size"]): record}, p)
        assert not im["regions"]
    im.update(regions=[PANEL], approved=True)
    path = folder / "images" / im["filename"]
    path.write_bytes(path.read_bytes()[:-1] + b"X")
    with pytest.raises(ValueError, match="content changed"):
        db.publish(folder, root, p)


def test_mask_seam_and_tab():
    groups = ai.stitch_masks(
        [
            (0.9, (0, 0, 512, 512), (270, 20, 512, 370), np.ones((350, 242), np.uint8)),
            (
                0.8,
                (384, 0, 896, 512),
                (384, 20, 620, 370),
                np.ones((350, 236), np.uint8),
            ),
            (0.7, (384, 0, 896, 512), (384, 371, 400, 380), np.ones((9, 16), np.uint8)),
        ]
    )
    assert len(groups) == 2 and groups[0][2].sum() == 350 * 350

    class Predictor:
        def set_image(self, image):
            pass

        def predict(self, **kwargs):
            mask = np.zeros((1000, 1000), bool)
            mask[150:900, 150:850] = True
            mask[50:150, 480:520] = True
            return [mask], [1.0], None

    panel = ai.sam_polygon(Predictor(), np.zeros((1000, 1000, 3), np.uint8))
    assert min(panel["shape_attributes"]["all_points_y"]) == 150


def test_package_dialog_and_offline_inference(dirs, app, monkeypatch):
    from pathlib import Path

    from panel_annotator import packages
    from panel_annotator.__main__ import RunModel
    from panel_annotator.package_dialog import CreatePackage

    torch = pytest.importorskip("torch")
    local, root, src = dirs
    monkeypatch.setattr(ai, "hardware", lambda: ("CPU", ["vit_b"]))
    db.setup(root)
    db.dump(local / "connection.json", {"root": str(root)})
    win = Window(local)
    wait(win, app)
    helper = src / "layers"
    helper.mkdir()
    (helper / "block.py").write_text("from torch.nn import Conv2d\n")
    model = torch.nn.Conv2d(3, 1, 1)
    model.weight.data.zero_()
    model.bias.data.fill_(-4)
    weight = src / "demo.ckpt"
    torch.save(
        {
            "state_dict": {
                "model." + key: value for key, value in model.state_dict().items()
            }
        },
        weight,
    )
    dialog = CreatePackage(win)
    dialog.name.setText("MyNet")
    dialog.script.setPlainText("""from .layers.block import Conv2d
def build_model(config):
    return Conv2d(3,1,1)
def preprocess(image, config):
    import torch
    return torch.from_numpy(image).permute(2,0,1).float()/255
def postprocess(output, config):
    return output.sigmoid()
""")
    dialog.helpers.setText(str(src))
    dialog.weight.setText(str(weight))
    dialog.settings.setPlainText(
        dialog.settings.toPlainText().replace(
            '"remove_prefix": ""', '"remove_prefix": "model."'
        )
    )
    dialog.confirm()
    source = packages.create(*dialog.args)
    assert list(packages.discover(root)) == [("Semantic", source)]
    with pytest.raises(ValueError, match="already exists"):
        packages.create(*dialog.args)
    cached = packages.snapshot(local, "Semantic", source)
    assert not list(packages.tested(local))
    with pytest.raises(ValueError, match="approval"):
        packages.verify(local, "Semantic", cached)
    result = []
    win.work(
        "Compatibility",
        lambda _: packages.test_model(local, "Semantic", cached, "cpu"),
        result.append,
    )
    wait(win, app)
    assert result == ["cpu"]
    win.refresh()
    wait(win, app)
    new = NewProject(win)
    new.mode.setCurrentText("Semantic")
    assert Path(new.hole.currentData()) == cached / "config.json"
    opts = RunModel(win, "holes", {"images": [{}]}).model.currentData()
    assert Path(opts["model"]) == cached / "config.json"
    win.close()
    root.rename(root.with_name("offline"))
    folder = db.create(local, None, "Test", src, {"mode": "Manual"})
    p = db.read(folder / "project.json")
    p["images"][0]["regions"] = [PANEL]
    ai.run_selected(folder, p, print, dict(opts, threshold=0.5), [0], "cpu")
    im = db.read(folder / "project.json")["images"][0]
    assert im["processed"] and im["regions"] == [PANEL]
    (cached / "layers" / "block.py").write_text("# changed")
    with pytest.raises(ValueError, match="changed"):
        packages.verify(local, "Semantic", cached)


def test_package_discovery_and_failed_test(dirs):
    from panel_annotator import packages

    torch = pytest.importorskip("torch")
    local, root, src = dirs
    db.setup(root)
    weight = src / "bad.pt"
    torch.save({}, weight)
    flag = src / "imported"
    script = f"""from pathlib import Path
Path({str(flag)!r}).touch()
import torch
def build_model(config):
    return torch.nn.Conv2d(3,1,1)
"""
    source = packages.create(
        root, "Semantic", "Broken", script, weight, dict(architecture={}, checkpoint={})
    )
    assert list(packages.discover(root))
    cached = packages.snapshot(local, "Semantic", source)
    assert not flag.exists()
    with pytest.raises(RuntimeError, match="Missing key"):
        packages.test_model(local, "Semantic", cached, "cpu")
    assert flag.exists() and not list(packages.tested(local))
    (source / "model.py").write_text(script + "\n")
    assert packages.snapshot(local, "Semantic", source) != cached


def test_custom_instance(dirs):
    from panel_annotator import packages

    torch = pytest.importorskip("torch")
    local, root, src = dirs
    db.setup(root)
    weight = src / "instance.pth"
    torch.save({"model_state_dict": {}}, weight)
    script = """import torch
class Model(torch.nn.Module):
    def forward(self,x):
        masks=torch.zeros((1,512,512))
        masks[0,80:100,80:100]=1
        return {"scores":torch.tensor([0.8]),"masks":masks}
def build_model(config):
    return Model()
"""
    source = packages.create(
        root, "Instance", "Masks", script, weight, dict(architecture={}, checkpoint={})
    )
    cached = packages.snapshot(local, "Instance", source)
    packages.test_model(local, "Instance", cached, "cpu")
    folder = db.create(
        local,
        None,
        "Trial",
        src,
        dict(mode="Instance", threshold=0.5, model=str(cached / "config.json")),
    )
    p = db.read(folder / "project.json")
    p["images"][0]["regions"] = [PANEL]
    ai.run(folder, p, print, "cpu")
    assert len(p["images"][0]["regions"]) == 5


def test_package_output_contract():
    from types import SimpleNamespace

    from panel_annotator.package_worker import predict

    torch = pytest.importorskip("torch")

    def run(output, settings):
        return predict(
            SimpleNamespace(),
            lambda x: output,
            {"output": settings},
            "Semantic",
            "cpu",
            np.zeros((512, 512, 3), np.uint8),
        )[0]

    with pytest.raises(ValueError, match="512"):
        run(torch.ones(1, 1, 128, 128), {})
    result = run(
        SimpleNamespace(logits=torch.zeros(1, 2, 128, 128)),
        {"activation": "softmax", "resize": True},
    )
    assert result.shape == (512, 512) and np.allclose(result, 0.5)
    with pytest.raises(ValueError, match="probabilities"):
        run(torch.full((512, 512), 2.0), {"activation": "none"})


@pytest.mark.parametrize(
    "mode,name", [("Semantic", "ExampleUNet"), ("Instance", "ExampleMaskRCNN")]
)
def test_admin_reference_packages(dirs, mode, name):
    from panel_annotator import packages

    local, root, _ = dirs
    assert db.setup(root) == []
    folder = root / "Models" / "Examples" / mode / name
    cfg = db.read(folder / "config.json")
    assert cfg["task"] == packages.MODES[mode]
    weight = folder / cfg["checkpoint"]["file"]
    assert weight.read_bytes() == b""
    assert (folder / "README.md").is_file()
    script = folder / "model.py"
    original = script.read_bytes()
    compile(original, "model.py", "exec")
    if mode == "Semantic":
        (folder / "layers/blocks.py").unlink()
    script.unlink()
    weight.write_bytes(b"admin-supplied content")
    (folder / "config.json").write_text("admin notes")
    (folder / "unrelated.pth").write_bytes(b"extra")
    assert db.setup(root) == []
    assert script.read_bytes() == original
    if mode == "Semantic":
        assert (folder / "layers/blocks.py").is_file()
    assert weight.read_bytes() == b"admin-supplied content"
    assert (folder / "config.json").read_text() == "admin notes"
    assert not list(packages.discover(root))
    assert not list(packages.tested(local))
    assert not (local / "Models/Examples").exists()
    weight.unlink()
    db.setup(root)
    assert weight.read_bytes() == b""
    folder.rename(root / "backup")
    db.setup(root)
    assert db.read(folder / "config.json") == cfg
    assert weight.read_bytes() == b""
    assert (root / "backup" / "config.json").read_text() == "admin notes"
    # Only the admin's deployed copy should be visible.
    active = root / "Models" / "Holes" / mode / "Production_v1"
    active.mkdir()
    db.dump(active / "config.json", cfg)
    assert list(packages.discover(root)) == [(mode, active)]


def test_lock_filter_and_estimate(dirs, app, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    local, root, src = dirs
    db.setup(root)
    db.dump(local / "connection.json", {"root": str(root)})
    folder = db.create(local, None, "Active", src, dict(mode="Manual"))
    other = db.create(local, None, "Published", src, dict(mode="Manual"))
    state = db.read(other / "project.json")
    db.dump(other / "project.json", dict(state, status="Completed"))
    monkeypatch.setattr(ai, "hardware", lambda: ("CPU", []))
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[1]))
    first = Window(local)
    second = Window(local)
    wait(first, app)
    wait(second, app)
    form = NewProject(first)
    form.source.setText(str(src))
    form.estimate_images()
    assert "MiB" in form.estimate.text()
    first.status_filter.setCurrentText("Completed")
    assert first.entries[first.table.currentRow()][0] == other
    first.search.setText("Active")
    assert first.table.currentRow() == -1
    first.status_filter.setCurrentIndex(0)
    assert first.entries[first.table.currentRow()][0] == folder
    first.open_selected()
    app.processEvents()
    second.editor(folder)
    assert warnings == ["Project unavailable"] and not second.project_lock
    first.centralWidget().leave()
    second.editor(folder)
    app.processEvents()
    assert second.project_lock[0] == folder
    second.close()
    assert not (folder / ".editor.lock").exists()
    first.close()


def test_category_rename_and_review(dirs, app, monkeypatch):
    from PySide6.QtWidgets import QInputDialog, QMessageBox

    from panel_annotator.editor import Editor

    local, _, src = dirs
    (src / "second.png").write_bytes((src / "panel.png").read_bytes())
    folder = db.create(local, None, "Review", src, dict(mode="Manual"))
    p = db.read(folder / "project.json")
    p["categories"].append("custom")
    for im in p["images"]:
        im.update(
            regions=[PANEL, ai.region([(44, 44), (60, 44), (50, 50)], "custom")],
            approved=True,
        )
    ed = Editor(folder, p)
    ed.resize(1300, 900)
    ed.show()
    app.processEvents()
    ed.cat.setCurrentText("custom")
    monkeypatch.setattr(
        QInputDialog, "getText", lambda *args, **kwargs: ("new label", True)
    )
    monkeypatch.setattr(
        QMessageBox, "question", lambda *args, **kwargs: QMessageBox.Yes
    )
    ed.c.clip = [ed.c.im["regions"][1]]
    ed.rename()
    assert ed.c.category == "new label"
    for im in db.read(folder / "project.json")["images"]:
        assert (
            not im["approved"]
            and im["regions"][1]["region_attributes"]["type"] == "new label"
        )
    ed.checks["new label"].setChecked(False)
    assert "new label" in ed.c.hidden
    ed.panel_scope.setChecked(True)
    ed.guide_zoom.setCurrentIndex(2)
    ed.guide()
    ed.step(1)
    assert ed.c.zoom == 4 and ed.c.im["review"]["visited"] == 2
    ed.images.setCurrentRow(1)
    ed.images.setCurrentRow(0)
    assert ed.area.text().startswith("Area 2 of")
    ed.step(-1)
    assert ed.c.im["review"]["visited"] == 2
    ed.rotate_left()
    assert "review" not in ed.c.im and not ed.images.item(0).icon().isNull()
    ed.auto_portrait()
    assert db.read(folder / "project.json")["images"][0]["rotation"] == 270
    ed.close()


def test_stop_and_mixed_thresholds(dirs, monkeypatch):
    local, _, src = dirs
    (src / "second.png").write_bytes((src / "panel.png").read_bytes())
    folder = db.create(local, None, "Mix", src, dict(mode="Manual"))
    p = db.read(folder / "project.json")
    for im, mode in zip(p["images"], ["Semantic", "Instance"]):
        im.update(
            regions=[PANEL],
            processed=True,
            hole_model=dict(mode=mode, model=mode + ".pth"),
            review={"index": 1},
        )
    db.dump(folder / "project.json", p)
    opts = dict(mode="Semantic", model="fallback", reuse_models=True, threshold=0.73)
    seen = []
    control = ai.JobControl(lambda _: None)

    def simulate(folder, part, report, *args, **kwargs):
        seen.append(part["options"]["model"])
        for im in part["images"]:
            im.update(processed=True, pending_holes=False)
        if len(seen) == 1:
            control.stop()
        report("tile")

    monkeypatch.setattr(ai, "run", simulate)
    with pytest.raises(ai.InferenceStopped):
        ai.run_selected(folder, p, control, opts, [0, 1])
    assert db.read(folder / "project.json") == p
    ai.run_selected(folder, p, print, opts, [0, 1])
    assert seen[1:] == ["Semantic.pth", "Instance.pth"]
    saved = db.read(folder / "project.json")
    assert saved["options"]["threshold"] == 0.73
    assert all("review" not in im for im in saved["images"])


def test_inference_controls(dirs, app, monkeypatch):
    from threading import Event

    from panel_annotator.__main__ import InferenceDialog

    local, _, _ = dirs
    monkeypatch.setattr(ai, "hardware", lambda: ("CPU", []))
    win = Window(local)
    wait(win, app)
    gate = Event()
    result = []

    def process(report):
        gate.wait(5)
        report("Tile")
        return "Completed"

    win.work("Test", process, result.append, interruptible=True)
    assert isinstance(win.busy, InferenceDialog)
    win.busy.pause_button.click()
    gate.set()
    assert not win.task.control.active.is_set()
    win.busy.stop_button.click()
    wait(win, app)
    assert result[0].startswith("Stopped")
    win.close()


def test_via_draft_metadata(dirs):
    local, _, src = dirs
    folder = db.create(local, None, "Draft", src, dict(mode="Manual"))
    p = db.read(folder / "project.json")
    data = db.via(p)
    record = next(iter(data.values()))
    record["file_attributes"] = {"batch": "Test"}
    record["regions"] = [
        dict(
            shape_attributes=dict(name="rect", x=12, y=13, width=4, height=7),
            region_attributes=dict(type="hole", note="check"),
        )
    ]
    db.import_via(data, p)
    result = next(iter(db.via(p).values()))
    assert result["file_attributes"] == {"batch": "Test"}
    assert result["regions"][0]["region_attributes"]["note"] == "check"
    with pytest.raises(ValueError, match="panel"):
        db.reviewable(p["images"][0])
