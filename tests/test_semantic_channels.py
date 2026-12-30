from types import SimpleNamespace

import numpy as np
import pytest

from panel_annotator import inference, packages, storage
from panel_annotator.onnx_model import OnnxModel, semantic_map
from panel_annotator.package_worker import predict


def pair():
    hole = np.full((512, 512), 0.07, dtype=np.float32)
    hole[30:40, 430:442] = 0.93
    return np.stack([1 - hole, hole])


def torch_map(data, spec, *, hook=False):
    torch = pytest.importorskip("torch")
    module = SimpleNamespace()
    if hook:
        module.postprocess = lambda output, config: output
    return predict(
        module,
        lambda _: torch.from_numpy(data),
        {"output": spec},
        "Semantic",
        "cpu",
        np.zeros((512, 512, 3), dtype=np.uint8),
    )[0]


@pytest.mark.parametrize("read", [torch_map, semantic_map])
@pytest.mark.parametrize("batched", [False, True])
def test_two_probability_channels(read, batched):
    maps = pair()
    data = maps[None] if batched else maps
    for spec in ({}, {"activation": "auto"}, {"activation": "none", "channel": 1}):
        result = read(data, spec)
        assert np.array_equal(result, maps[1])
    assert np.array_equal(read(data, {"activation": "none", "channel": 0}), maps[0])
    assert np.allclose(read(np.log(data), {"activation": "softmax"}), maps[1])
    assert np.allclose(read(np.zeros_like(maps[0]), {}), 0.5)


@pytest.mark.parametrize("read", [torch_map, semantic_map])
def test_invalid_channel_settings(read):
    data = pair()[None]
    with pytest.raises(ValueError, match="channel"):
        read(data, {"activation": "none", "channel": 2})
    with pytest.raises(ValueError, match="softmax"):
        read(data, {"activation": "sigmoid"})
    with pytest.raises(ValueError):
        read(np.repeat(data, 2, axis=0), {})
    data[0, 0, 0, 0] = -1
    with pytest.raises(ValueError, match="probabilities"):
        read(data, {})


def test_postprocess_returns_both_probabilities():
    maps = pair()
    assert np.array_equal(
        torch_map(maps[None], {"activation": "softmax"}, hook=True), maps[1]
    )


def test_two_logit_builtin_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    path = tmp_path / "net.pt"
    model = inference.unet(2)
    with torch.no_grad():
        model.head.weight.zero_()
        model.head.bias.copy_(torch.tensor([0.0, np.log(3.0)]))
    torch.save({"state_dict": model.state_dict()}, path)
    loaded = inference.load(inference.unet_from_state, path, "cpu")
    with torch.no_grad():
        probabilities = inference.unet_probabilities(loaded(torch.zeros(1, 3, 32, 32)))
    assert probabilities.shape == (32, 32)
    assert torch.allclose(probabilities, torch.full_like(probabilities, 0.75))


@pytest.mark.parametrize("hook", [False, True])
def test_checkpoint_to_onnx_preserves_two_channels(tmp_path, hook):
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from panel_annotator.package_worker import session

    list(storage.models(tmp_path))
    weight = tmp_path / "holes.ckpt"
    torch.save({"state_dict": {}}, weight)
    script = """import torch

class Net(torch.nn.Module):
    def forward(self, x):
        hole = x[:, :1]
        return torch.cat((1 - hole, hole), dim=1)

def build_model(config):
    return Net()
"""
    if hook:
        script += "\ndef postprocess(output, cfg): return output\n"
    source = packages.create(
        tmp_path,
        "Semantic",
        "TestNet",
        script,
        weight,
        {"checkpoint": {}, "architecture": {}},
    )
    mode, root, dest = packages.prepare_conversion(
        tmp_path, source, tmp_path, "Converted"
    )
    tile = np.full((512, 512, 3), 32, np.uint8)
    tile[30:40, 430:442, 0] = 220
    expected = tile[:, :, 0].astype(np.float32) / 255
    with session(root, mode, "cpu") as (infer, _):
        assert np.array_equal(infer(tile)[0], expected)
    packages.convert(tmp_path, mode, root, tmp_path, dest.name, print)
    config = storage.read(dest / "config.json")
    model = OnnxModel(dest, config, mode, "cpu")
    assert np.array_equal(model(tile)[0], expected)
    # A high threshold detects a small hole crossing two overlapping tiles.
    rgb = np.full((512, 896, 3), 32, np.uint8)
    rgb[:, :512] = tile
    panel = np.array([[0, 0], [895, 0], [895, 511], [0, 511]], np.int32)
    regions = inference.semantic_regions(rgb, panel, lambda x: model(x)[0], 0.85)
    assert len(regions) == 1
    shape = regions[0]["shape_attributes"]
    assert set(shape["all_points_x"]) == {430, 441}
    assert set(shape["all_points_y"]) == {30, 39}
