import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication, QWidget

from panel_annotator import inference as ai
from panel_annotator import packages, storage
from panel_annotator.onnx_model import instance_maps, semantic_map
from panel_annotator.package_dialog import CreatePackage


def graph(instance=False):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    from examples.make_onnx_demo import make_graph

    return make_graph(instance).SerializeToString()


@pytest.mark.parametrize("mode", ["Semantic", "Instance"])
def test_onnx_package_lifecycle(tmp_path, mode, monkeypatch):
    model = tmp_path / "sample.onnx"
    model.write_bytes(graph(mode == "Instance"))
    app = QApplication.instance() or QApplication([])
    parent = QWidget()
    parent.home = tmp_path / "local"
    parent.common = tmp_path / "share"
    parent.common.mkdir()
    assert storage.setup(parent.common) == []
    assert list(packages.discover(parent.common)) == []
    example = parent.common / "Models" / "Examples" / mode / ("ONNX" + mode)
    assert (example / "model.onnx").read_bytes() == b""
    assert not (example / "model.py").exists()
    form = CreatePackage(parent)
    form.weight.setText(str(model))
    form.mode.setCurrentText(mode)
    assert form.tabs.currentWidget() is form.graph_settings[mode]
    form.name.setText("Demo")
    form.confirm()
    src = packages.create(*form.args)
    assert sorted(p.name for p in src.iterdir()) == ["config.json", "sample.onnx"]
    assert storage.read(src / "config.json")["framework"] == "onnx"
    cached = packages.snapshot(parent.home, mode, src)
    assert not list(packages.tested(parent.home))
    assert packages.test_model(parent.home, mode, cached, "cpu") == "cpu"
    family, config = next(iter(packages.tested(parent.home)))
    assert family == f"Holes/{mode}/Custom"
    parent.common.rename(tmp_path / "offline")
    images = tmp_path / "images"
    images.mkdir()
    image = QImage(896, 512, QImage.Format_RGB32)
    image.fill(Qt.black)
    for y in range(50, 65):
        for x in range(440, 460):
            image.setPixelColor(x, y, Qt.red)
    assert image.save(str(images / "tile.png"))
    folder = storage.create(parent.home, None, "Demo", images, dict(mode="Manual"))
    project = storage.read(folder / "project.json")
    panel = ai.region([(0, 0), (895, 0), (895, 511), (0, 511)], "panel")
    project["images"][0]["regions"] = [panel]
    # No import of torch in the application when panels are already available.
    monkeypatch.setitem(sys.modules, "torch", None)
    ai.run_selected(
        folder,
        project,
        lambda _: None,
        dict(mode=mode, model=str(config), threshold=0.5),
        [0],
        "cpu",
    )
    im = storage.read(folder / "project.json")["images"][0]
    assert im["processed"] and len(im["regions"]) == 2 and im["regions"][0] == panel
    shape = im["regions"][1]["shape_attributes"]
    assert set(shape["all_points_x"]) == {440, 459}
    assert set(shape["all_points_y"]) == {50, 64}
    (cached / "sample.onnx").write_bytes(b"modified")
    with pytest.raises(ValueError, match="changed"):
        packages.verify(parent.home, mode, cached)
    app.processEvents()


def test_onnx_contract_errors(tmp_path):
    storage.setup(tmp_path)
    model = tmp_path / "bad.onnx"
    model.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="Python"):
        packages.create(tmp_path, "Semantic", "Bad", "import sys", model, {})
    src = packages.create(tmp_path, "Semantic", "Bad", "", model, {})
    (src / "model.py").write_text('raise Exception("unexpected execution")')
    with pytest.raises(ValueError, match="Python"):
        packages.snapshot(tmp_path, "Semantic", src)
    with pytest.raises(ValueError, match="512"):
        semantic_map(np.ones((1, 1, 128, 128)), {})
    with pytest.raises(ValueError, match="probabilities"):
        semantic_map(np.full((512, 512), 2.0), {"activation": "none"})
    with pytest.raises(ValueError, match="scores"):
        instance_maps([1, 1], np.zeros((1, 512, 512)))
    scores, masks = instance_maps(np.empty((1, 0)), np.empty((1, 0, 1, 512, 512)))
    assert scores.shape == (0,) and masks.shape == (0, 512, 512)
    two_channels = np.zeros((1, 2, 128, 128))
    two_channels[:, 1] = np.log(3)
    assert np.allclose(
        semantic_map(two_channels, dict(activation="softmax", channel=1, resize=True)),
        0.75,
    )


def test_wrong_output_fails_before_approval(tmp_path):
    model = tmp_path / "model.onnx"
    model.write_bytes(graph())
    storage.setup(tmp_path)
    src = packages.create(
        tmp_path, "Semantic", "Wrong", "", model, dict(output=dict(name="unknown"))
    )
    root = packages.snapshot(tmp_path, "Semantic", src)
    with pytest.raises(RuntimeError, match="Available ONNX outputs"):
        packages.test_model(tmp_path, "Semantic", root, "cpu")
    assert not list(packages.tested(tmp_path))


def test_onnx_input_normalization_and_shape(tmp_path):
    from panel_annotator.onnx_model import OnnxModel

    raw = graph()
    import onnx

    (tmp_path / "sample.onnx").write_bytes(raw)
    cfg = dict(
        checkpoint=dict(file="sample.onnx"),
        input=dict(mean=[0.5, 0, 0], std=[0.5, 1, 1]),
    )
    model = OnnxModel(tmp_path, cfg, "Semantic", "cpu")
    image = np.zeros((512, 512, 3), np.uint8)
    image[5, 6, 0] = 255
    output = model(image)[0]
    assert output[5, 6] == pytest.approx(1 / (1 + np.exp(-5)))
    assert output[0, 0] == pytest.approx(1 / (1 + np.exp(15)))
    modified = onnx.load_model_from_string(raw)
    modified.graph.input[0].type.tensor_type.shape.dim[1].dim_value = 1
    # Update the convolution's channel count to keep the graph valid.
    modified.graph.initializer[0].dims[1] = 1
    del modified.graph.initializer[0].float_data[1:]
    (tmp_path / "wrong.onnx").write_bytes(modified.SerializeToString())
    cfg["checkpoint"]["file"] = "wrong.onnx"
    with pytest.raises(ValueError, match="input"):
        OnnxModel(tmp_path, cfg, "Semantic", "cpu")
