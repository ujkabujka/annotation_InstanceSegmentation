import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import pytest
from PySide6.QtWidgets import QApplication, QMessageBox, QWidget

from panel_annotator import checkpoint, packages, storage
from panel_annotator.inspector import CheckpointInspector


def sample(tmp_path):
    torch = pytest.importorskip("torch")
    marker = tmp_path / "factory-ran"
    script = f"""from pathlib import Path
from torch import nn

class Net(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.encoder = nn.Conv2d(channels, 64, 3)
        self.head = nn.Conv2d(64, 1, 1)

    def load_state_dict(self, *args, **kwargs):
        raise AssertionError("Inspection must not apply weights")

    def forward(self, *args):
        raise AssertionError("Inspection must not run inference")

def make(params):
    Path({str(marker)!r}).touch()
    return Net(params['channels'])
"""
    source = tmp_path / "Example"
    source.mkdir()
    (source / "model.py").write_text(script)
    cfg = dict(
        task="semantic_segmentation",
        checkpoint=dict(file="example.ckpt", remove_prefix="model."),
        architecture=dict(factory="make", parameters=dict(channels=8)),
    )
    storage.dump(source / "config.json", cfg)
    torch.save(
        dict(
            hyper_parameters=dict(learning_rate=0.0001, model=dict(classes=2)),
            epoch=11,
            global_step=1200,
            state_dict={
                "model.encoder.weight": torch.zeros(64, 3, 3, 3),
                "model.encoder.bias": torch.zeros(64),
                "model.head.weight": torch.zeros(2, 64, 1, 1),
                "model.extra": torch.tensor(1),
            },
        ),
        source / "example.ckpt",
    )
    return source, marker


def test_inspector_and_trust(tmp_path, monkeypatch):
    source, marker = sample(tmp_path)
    app = QApplication.instance() or QApplication([])
    window = QWidget()
    window.home = tmp_path / "home"
    window.work = lambda title, fn, done, **kwargs: done(fn(print))
    form = CheckpointInspector(window, str(source / "config.json"))
    form.read()
    assert not marker.exists()
    assert form.data["key"] == "state_dict" and form.data["prefix"] == "model."
    assert form.data["metadata"]["hyper_parameters"]["model"]["classes"] == 2
    assert '"epoch": 11' in form.details.toPlainText()
    assert form.data["architecture"]["parameters"]["channels"] == 8
    assert all(row["status"] == "Unchecked" for row in form.data["rows"])
    monkeypatch.setattr(QMessageBox, "exec", lambda self: QMessageBox.Cancel)
    form.compare()
    assert not marker.exists()
    monkeypatch.setattr(QMessageBox, "exec", lambda self: QMessageBox.Yes)
    form.compare()
    assert marker.exists()
    assert not list(packages.tested(window.home))
    rows = form.data["rows"]
    assert [(r["name"], r["status"]) for r in rows] == [
        ("encoder.weight", "Shape mismatch"),
        ("encoder.bias", "Match"),
        ("head.weight", "Shape mismatch"),
        ("extra", "Unexpected"),
        ("head.bias", "Missing"),
    ]
    assert rows[0]["checkpoint"] == [64, 3, 3, 3] and rows[0]["model"] == [64, 8, 3, 3]
    assert rows[2]["checkpoint"] == [2, 64, 1, 1] and rows[2]["model"] == [1, 64, 1, 1]
    assert rows[3]["checkpoint"] == [] and rows[4]["checkpoint"] is None
    assert form.only.isChecked() and form.table.isRowHidden(1)
    form.query.setText("model.head")
    assert not form.table.isRowHidden(2) and form.table.isRowHidden(0)
    form.source.setText("another.ckpt")
    assert not form.compare_button.isEnabled() and not form.table.rowCount()
    form.close()
    app.processEvents()


def test_standalone_and_wrong_key(tmp_path):
    torch = pytest.importorskip("torch")
    path = tmp_path / "raw.pt"
    torch.save({"layer": torch.ones(2, 4)}, path)
    report = checkpoint.read_checkpoint(path)
    assert report["elements"] == 8 and not report["comparable"]
    assert report["key"] == "(root)" and report["metadata"] == {}
    source, marker = sample(tmp_path)
    cfg = storage.read(source / "config.json")
    cfg["checkpoint"]["state_dict_key"] = "wrong"
    storage.dump(source / "config.json", cfg)
    report = checkpoint.inspect_file(source / "example.ckpt")
    assert "wrong" in report["warning"] and not report["comparable"]
    assert report["rows"][0]["name"] == "model.encoder.weight"
    assert not marker.exists()


def test_inspector_rejects_changed_cache(tmp_path):
    source, marker = sample(tmp_path)
    home = tmp_path / "home"
    cached = packages.snapshot(home, "Semantic", source)
    (cached / "model.py").write_text("raise AssertionError")
    with pytest.raises(ValueError, match="changed"):
        checkpoint.compare_snapshot(home, "Semantic", cached)
    assert not marker.exists()


def test_inspector_never_unpickles_custom_objects(tmp_path):
    torch = pytest.importorskip("torch")
    path = tmp_path / "unsafe.ckpt"
    from types import SimpleNamespace

    torch.save(
        dict(hyper_parameters=SimpleNamespace(x=1), state_dict=dict(a=torch.ones(3))),
        path,
    )
    with pytest.raises(ValueError, match="Restricted"):
        checkpoint.inspect_file(path)
