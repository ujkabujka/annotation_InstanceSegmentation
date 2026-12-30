import os
import weakref

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from copy import deepcopy

import numpy as np
import pytest
from PySide6.QtCore import QPointF, Qt, QThread
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from panel_annotator import inference, storage
from panel_annotator.__main__ import RunModel, Window
from panel_annotator.editor import Editor
from panel_annotator.panel_dialog import PanelDialog
from panel_annotator.refinement import PanelSession, simplify, start_session

PANEL = [(80, 60), (250, 61), (440, 60), (700, 60), (700, 420), (80, 420)]


class Predictor:
    def __init__(self):
        self.encoded = 0
        self.calls = []
        self.threads = []

    def set_image(self, image):
        self.encoded += 1
        self.h, self.w = image.shape[:2]
        self.input_size = (round(1024 * self.h / self.w), 1024)

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        self.threads.append(QThread.currentThread())
        masks = np.zeros((3, self.h, self.w), bool)
        masks[0, 60:421, 80:701] = True
        masks[1, 80:421, 90:701] = True
        masks[2, 40:421, 90:701] = True
        logits = np.stack([np.full((256, 256), i + 1, np.float32) for i in range(3)])
        return masks, [0.81, 0.94, 0.62], logits


@pytest.fixture
def editor(tmp_path):
    app = QApplication.instance() or QApplication([])
    src = tmp_path / "images"
    src.mkdir()
    pic = QImage(800, 480, QImage.Format_RGB32)
    pic.fill(Qt.gray)
    assert pic.save(str(src / "sample.png"))
    folder = storage.create(tmp_path / "home", None, "Demo", src, dict(mode="Manual"))
    project = storage.read(folder / "project.json")
    p = inference.region(PANEL, "panel")
    p["region_attributes"]["material"] = "steel"
    hole = dict(
        region_attributes=dict(type="natural"),
        shape_attributes=dict(name="circle", cx=80, cy=200, r=9),
    )
    project["images"][0].update(regions=[hole, p], approved=True)
    project["options"]["mode"] = "Semantic"
    ed = Editor(folder, project)
    ed.resize(1600, 900)
    ed.show()
    app.processEvents()
    ed.c.fit()
    yield ed
    ed.close()
    app.processEvents()


def wait(widget):
    for _ in range(800):
        QTest.qWait(15)
        if not widget.task:
            return
    pytest.fail("Worker did not finish")


def test_edge_selection_repeated_edits_and_redraw(editor):
    c = editor.c
    calls = []
    editor.process.connect(lambda: calls.append(True))
    original = deepcopy(c.im["regions"])

    def click(x, y, mod=Qt.NoModifier):
        QTest.mouseClick(
            c.viewport(), Qt.LeftButton, mod, c.mapFromScene(QPointF(x, y))
        )

    click(350, 250)
    assert not c.selected and not c.panel
    click(80, 200)
    assert c.selected == {0} and not c.panel
    click(80, 300)
    assert c.panel and c.selected == {1} and c.im["approved"]
    click(80, 300, Qt.ControlModifier)
    assert c.selected == {1} and len(inference.panel_of(c.im)) == 7
    click(80, 300, Qt.ShiftModifier)
    assert c.selected == {1} and c.im["regions"] == original
    QTest.mousePress(c.viewport(), Qt.LeftButton, pos=c.mapFromScene(QPointF(80, 60)))
    QTest.mouseRelease(c.viewport(), Qt.LeftButton, pos=c.mapFromScene(QPointF(91, 77)))
    assert c.selected == {1}
    np.testing.assert_allclose(inference.panel_of(c.im)[0], [91, 77], atol=1)
    c.undo()
    assert c.im["regions"] == original
    editor.draw_panel()
    click(70, 80)
    QTest.keyClick(c, Qt.Key_Escape)
    assert c.im["regions"] == original
    for pt in [(70, 80), (690, 80), (690, 410), (65, 410)]:
        click(*pt)
    QTest.keyClick(c, Qt.Key_Return)
    assert c.im["regions"][0] == original[0]
    assert c.im["regions"][1]["region_attributes"] == original[1]["region_attributes"]
    assert not calls
    editor.edit_panel.setChecked(False)
    assert not c.selected and not c.panel


def test_simplify_and_cancel(editor):
    c = editor.c
    before = deepcopy(c.im)
    points = np.asarray(PANEL)
    assert len(simplify(points, count=5)) == 5
    assert len(simplify(points, tolerance=2)) == 4
    d = PanelDialog(editor, c)
    d.show()
    d.mode.setCurrentIndex(2)
    d.slider.setValue(4)
    assert len(d.panel["shape_attributes"]["all_points_x"]) == 4
    d.mode.setCurrentIndex(1)
    d.tolerance.setValue(800)
    assert not d.apply.isEnabled()
    d.tolerance.setValue(0)
    assert d.panel == inference.region(PANEL, "panel")
    QTest.keyClick(d.view, Qt.Key_Escape)
    assert not d.isVisible() and c.im == before


def test_predictor_geometry_and_feedback():
    model = Predictor()
    session = PanelSession(
        model,
        np.zeros((2048, 4096, 3), np.uint8),
        np.array([(1024, 512), (3072, 512), (3072, 1536), (1024, 1536)]),
    )
    first = session.predict()
    prior = model.calls[0]["mask_input"]
    assert prior.shape == (1, 256, 256) and prior.dtype == np.float32
    assert prior[0, 64, 128] > 0 and prior[0, 129, 128] < 0
    assert first.choice.score == 0.94
    assert list(first.choice.points.min(axis=0)) == [180, 160]
    session.predict(((1010, 500, 1), (270, 150, 0)), first.candidates[2])
    args = model.calls[-1]
    assert args["point_coords"].tolist() == [[505, 250], [135, 75]]
    assert args["point_labels"].tolist() == [1, 0]
    assert np.all(args["mask_input"] == 3) and model.encoded == 1
    unseeded = PanelSession(model, np.zeros((480, 800, 3), np.uint8))
    unseeded.predict()
    assert model.calls[-1]["point_labels"].tolist() == [1] * 5 + [0] * 4


def test_prompt_history_and_panel_commit(editor, monkeypatch):
    pytest.importorskip("torch")
    c = editor.c
    model = Predictor()
    monkeypatch.setattr(inference, "sam_predictor", lambda *args: model)
    session, initial = start_session(
        None,
        None,
        editor.folder,
        c.im,
        {"sam": ["vit_b", "test"]},
        True,
        lambda _: None,
    )
    before = deepcopy(c.im)
    d = PanelDialog(editor, c, session, initial)
    d.show()
    QTest.qWait(20)
    assert c.im["rotation"] == d.view.im["rotation"] == 270
    d.choices[2].click()
    assert d.panel["shape_attributes"]["all_points_y"][0] == 40
    for x, y, button in [(120, 230, Qt.LeftButton), (750, 100, Qt.RightButton)]:
        pos = d.view.mapFromScene(QPointF(x, y))
        QTest.mouseClick(d.view.viewport(), button, pos=pos)
        assert not d.apply.isEnabled()
        wait(d)
    assert model.encoded == 1
    assert all(t != editor.thread() for t in model.threads[1:])
    assert np.all(model.calls[1]["mask_input"] == 3)
    assert model.calls[-1]["point_labels"].tolist() == [1, 0]
    np.testing.assert_allclose(
        model.calls[-1]["point_coords"], [[120, 230], [750, 100]], atol=2
    )
    QTest.keyClick(d.view, Qt.Key_Z, Qt.ControlModifier)
    assert len(d.view.clicks) == 1
    QTest.keyClick(d.view, Qt.Key_Y, Qt.ControlModifier)
    assert len(d.view.clicks) == 2
    d.reset.click()
    assert not d.view.clicks and len(model.calls) == 3
    QTest.keyClick(d.view, Qt.Key_Return)
    assert d.result() == d.DialogCode.Accepted and c.im == before
    calls = []
    editor.process.connect(lambda: calls.append(True))
    editor.apply_panel(d.panel)
    saved = storage.read(editor.folder / "project.json")["images"][0]
    assert saved["regions"][0] == before["regions"][0]
    assert saved["regions"][1]["region_attributes"]["material"] == "steel"
    assert saved["regions"][1]["shape_attributes"] == d.panel["shape_attributes"]
    assert not saved["approved"] and not calls and c.selected == {1}
    c.undo()
    assert c.im["regions"] == before["regions"]


def test_refinement_through_model_picker(editor, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    win = Window(tmp_path / "home")
    wait(win)
    model = Predictor()
    monkeypatch.setattr(inference, "sam_predictor", lambda *args: model)
    win.available = [("Panel/SAM/vit_b", tmp_path / "sam.pth")]
    monkeypatch.setattr(win, "refresh", lambda then: then())
    editor.save()
    win.editor(editor.folder)
    ed = win.centralWidget()
    before = deepcopy(ed.c.im["regions"])
    seen = []
    sessions = []

    def choose(d):
        seen.append(d.seed.isChecked())
        return 1

    def cancel(d):
        sessions.append(weakref.ref(d.session))
        seen.append(len(d.history[-1].candidates))
        return 0

    monkeypatch.setattr(RunModel, "exec", choose)
    monkeypatch.setattr(PanelDialog, "exec", cancel)
    ed.ask_model("refine")
    wait(win)
    assert seen == [True, 3]
    assert sessions[0]() is None
    assert ed.c.im["regions"] == before
    win.close()


def test_changed_original_blocks_refinement(editor, monkeypatch):
    pytest.importorskip("torch")
    im = editor.c.im
    original = deepcopy(im["regions"])
    path = editor.folder / "images" / im["filename"]
    path.write_bytes(bytes(im["size"]))
    monkeypatch.setattr(
        inference, "sam_predictor", lambda *a: pytest.fail("loaded model")
    )
    with pytest.raises(ValueError, match="Original content changed"):
        start_session(None, None, editor.folder, im, {}, True, lambda _: None)
    assert im["regions"] == original


def test_close_during_prediction_and_empty_candidates(editor):
    pytest.importorskip("torch")
    model = Predictor()
    session = PanelSession(model, np.zeros((480, 800, 3), np.uint8))
    initial = session.predict()
    initial.candidates.clear()
    original = deepcopy(editor.c.im)
    d = PanelDialog(editor, editor.c, session, initial)
    d.show()
    assert not d.apply.isEnabled()
    d.prompt(400, 220, 1)
    d.reject()
    wait(d)
    assert not d.isVisible() and not d.result()
    assert editor.c.im == original
