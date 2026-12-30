"""Export and compare the bundled two-level U-Net on a training machine."""

import argparse
import json
import sys
from pathlib import Path


def main():
    import numpy as np
    import onnxruntime as ort
    import torch

    examples = Path(__file__).resolve().parent
    source = examples / "ExampleUNet"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="New deployment directory")
    parser.add_argument("--checkpoint", type=Path, default=source / "demo.ckpt")
    args = parser.parse_args()

    sys.path.insert(0, str(source))
    from model import build_model, postprocess

    config = json.loads((source / "config.json").read_text(encoding="utf8"))
    net = build_model(config["architecture"]["parameters"])
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)[
        "state_dict"
    ]
    net.load_state_dict(
        {key.removeprefix("model."): value for key, value in state.items()}, strict=True
    )
    net.eval()
    torch.set_num_threads(4)
    tile = torch.rand(1, 3, 512, 512, generator=torch.Generator().manual_seed(7))
    import io

    graph = io.BytesIO()
    with torch.inference_mode():
        torch.onnx.export(
            net,
            tile,
            graph,
            opset_version=17,
            dynamo=False,
            input_names=["rgb"],
            output_names=["logits"],
        )
        expected = postprocess(net(tile), config).numpy()
    session = ort.InferenceSession(graph.getvalue(), providers=["CPUExecutionProvider"])
    logits = session.run(["logits"], {"rgb": tile.numpy()})[0]
    if logits.shape[1] == 2:
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        actual = exp / exp.sum(axis=1, keepdims=True)
    else:
        actual = np.exp(-np.logaddexp(0.0, -logits))
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
    print("Maximum probability difference", float(np.max(np.abs(actual - expected))))
    settings = json.loads(
        (examples / "ONNXSemantic" / "config.json").read_text(encoding="utf8")
    )
    if logits.shape[1] == 2:
        settings["output"].update(activation="softmax", channel=1)
    settings["name"] = args.destination.name
    args.destination.mkdir(parents=True, exist_ok=False)
    (args.destination / "model.onnx").write_bytes(graph.getvalue())
    (args.destination / "config.json").write_text(
        json.dumps(settings, indent=2), encoding="utf8"
    )
    print("Verified package", args.destination)


if __name__ == "__main__":
    main()
