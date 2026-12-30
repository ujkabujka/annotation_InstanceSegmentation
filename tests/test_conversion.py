import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
import pytest
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from panel_annotator import packages, storage
from panel_annotator.onnx_export import compare
from panel_annotator.onnx_model import OnnxModel
from panel_annotator.package_dialog import ConvertPackage, package_controls


def source_package(tmp_path, mode, hook=""):
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    source = tmp_path / "Custom"
    source.mkdir()
    cfg = {
        "task": packages.MODES[mode],
        "architecture": {"factory": "build", "parameters": {"width": 2}},
        "checkpoint": {"file": "weights.ckpt", "remove_prefix": "net."},
        "input": {"mean": [0.5, 0, 0], "std": [0.5, 1, 1]},
        "output": {"activation": "softmax", "channel": 0, "resize": True},
    }
    storage.dump(source / "config.json", cfg)
    forward = (
        'return {"logits": x[:, :2, ::2, ::2] * self.factor}'
        if mode == "Semantic"
        else 'return [{"scores": x[0, :2, 0, 0].sigmoid(), "masks": (x[0, :2, None] * self.factor[:, None]).sigmoid()}]'
    )
    (source / "helper.py").write_text(
        f"""import torch
class Model(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.factor = torch.nn.Parameter(torch.zeros(width, 1, 1))

    def forward(self, x):
        {forward}
"""
    )
    (source / "model.py").write_text(
        "from .helper import Model\ndef build(params): return Model(params['width'])\n"
        + hook
    )
    torch.save(
        {"state_dict": {"net.factor": torch.ones(2, 1, 1)}}, source / "weights.ckpt"
    )
    return source


@pytest.mark.parametrize("mode", ["Semantic", "Instance"])
def test_convert_checkpoint(tmp_path, mode):
    source = source_package(tmp_path, mode)
    before = packages.manifest(source, mode)
    target = tmp_path / "shared"
    list(storage.models(target))
    name = "Converted"
    task, root, dest = packages.prepare_conversion(tmp_path, source, target, name)
    assert task == mode
    assert packages.convert(tmp_path, mode, root, target, name, print) == dest
    assert packages.manifest(source, mode) == before
    assert sorted(p.name for p in dest.iterdir()) == ["config.json", "model.onnx"]
    assert list(packages.discover(target)) == [(mode, dest)]
    assert not list(packages.tested(tmp_path))
    config = storage.read(dest / "config.json")
    assert "architecture" not in config and config["framework"] == "onnx"
    engine = OnnxModel(dest, config, mode, "cpu")
    result = engine(np.zeros((512, 512, 3), np.uint8))
    if mode == "Semantic":
        assert np.allclose(result[0], 1 / (1 + np.exp(1)))
    else:
        assert result[1].shape == (2, 512, 512)
        assert np.allclose(result[1][1], 0.5)
    with pytest.raises(ValueError, match="already exists"):
        packages.prepare_conversion(tmp_path, source, target, name)
    with pytest.raises(ValueError, match="PyTorch"):
        packages.prepare_conversion(tmp_path, dest, target, "Other")


def test_conversion_rejects_incompatible_hook_and_changed_cache(tmp_path):
    source = source_package(
        tmp_path,
        "Semantic",
        "def preprocess(image, cfg): return image.transpose(2,0,1).astype('float32')\n",
    )
    list(storage.models(tmp_path))
    mode, root, dest = packages.prepare_conversion(tmp_path, source, tmp_path, "New")
    with pytest.raises(RuntimeError, match="Custom preprocess"):
        packages.convert(tmp_path, mode, root, tmp_path, "New", print)
    (root / "model.py").write_text("raise RuntimeError('must not run')")
    with pytest.raises(ValueError, match="changed"):
        packages.convert(tmp_path, mode, root, tmp_path, "New", print)
    assert not dest.exists() and not list(tmp_path.glob(".export-*"))
    assert not list(packages.tested(tmp_path))


def test_conversion_comparison_rejects_data_dependent_outputs():
    with pytest.raises(ValueError, match="results differ"):
        compare([np.ones(1)], [np.zeros(1)], ["scores"])


def test_mask_comparison_preserves_thresholded_pixels():
    compare([np.array([0.72])], [np.array([0.721])], ["masks"])
    with pytest.raises(ValueError, match="masks"):
        compare([np.array([0.5])], [np.array([0.500001])], ["masks"])
    with pytest.raises(ValueError, match="masks"):
        compare([np.array([0.7])], [np.array([0.8])], ["masks"])


def test_convert_button_and_dialog(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    window = QWidget()
    window.home = tmp_path / "local"
    window.common = tmp_path / "shared"
    source = window.common / "Models/Holes/Semantic/Demo"
    source.mkdir(parents=True)
    (source / "config.json").write_text("{}")
    dialog = QDialog(window)
    package_controls(window, dialog, QVBoxLayout(dialog))
    button = next(
        b
        for b in dialog.findChildren(QPushButton)
        if b.text().startswith("Convert to ONNX")
    )
    forms = []

    def check(form):
        forms.append(form)
        assert form.name.text() == "Demo_ONNX"
        form.confirm()
        return QDialog.Rejected

    monkeypatch.setattr(ConvertPackage, "exec", check)
    button.click()
    assert forms[0].args == (source, window.home, "Demo_ONNX")
    form = forms[0]
    form.source.setText(str(Path("other") / "MyModel"))
    form.destination.setCurrentIndex(1)
    form.confirm()
    assert form.args == (Path("other/MyModel"), window.common, "MyModel_ONNX")
    window.close()
    app.processEvents()


def test_conversion_cancel_at_trust_before_python(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    window = QWidget()
    window.home = tmp_path / "local"
    window.common = None
    list(storage.models(window.home))
    source = window.home / "Models/Holes/Semantic/Original"
    source.mkdir()
    storage.dump(
        source / "config.json",
        {
            "architecture": {},
            "task": "semantic_segmentation",
            "checkpoint": {"file": "input.ckpt"},
        },
    )
    (source / "model.py").write_text("raise RuntimeError('unexpected execution')")
    (source / "input.ckpt").write_bytes(b"dummy")
    jobs = []

    def work(title, fn, done, failed):
        jobs.append(title)
        done(fn(jobs.append))

    def accept(form):
        form.confirm()
        return form.result()

    def cancel(prompt):
        jobs.append(prompt.windowTitle())
        return QMessageBox.Cancel

    window.work = work
    monkeypatch.setattr(ConvertPackage, "exec", accept)
    monkeypatch.setattr(QMessageBox, "exec", cancel)
    dialog = QDialog(window)
    package_controls(window, dialog, QVBoxLayout(dialog))
    next(
        b
        for b in dialog.findChildren(QPushButton)
        if b.text().startswith("Convert to ONNX")
    ).click()
    assert jobs == ["Verifying PyTorch package…", "Trust and convert model?"]
    assert list(packages.discover(window.home)) == [("Semantic", source)]
    assert not list(packages.tested(window.home))
    window.close()
    app.processEvents()
