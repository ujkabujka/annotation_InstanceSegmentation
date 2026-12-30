"""CPU-only conversion of a trusted PyTorch snapshot inside the package worker."""

import numpy as np

from .onnx_model import OnnxModel
from .package_worker import load_model, predict, prepare_input, unpack


def settings_for(cfg, mode, custom):
    source = cfg.get("input", {})
    defaults = dict(
        size=[512, 512], color_space="RGB", scale=255, mean=[0] * 3, std=[1] * 3
    )
    spec = {k: source.get(k, v) for k, v in defaults.items()}
    if mode == "Instance":
        output = {"scores": "scores", "masks": "masks"}
    elif custom:
        output = {"name": "probabilities", "activation": "none"}
        if "channel" in cfg.get("output", {}):
            output["channel"] = cfg["output"]["channel"]
    else:
        options = cfg.get("output", {})
        output = {"name": "output", "activation": options.get("activation", "auto")}
        for key in ("channel", "resize"):
            if key in options:
                output[key] = options[key]
    return {"input": spec, "output": output}


def compare(expected, actual, names):
    for name, ref, result in zip(names, expected, actual, strict=True):
        if ref.shape != result.shape:
            detail = f"shapes {ref.shape} vs {result.shape}"
        else:
            # Box interpolation can shift mask probabilities slightly. Require
            # exactly the same binary pixels as the instance merger consumes.
            if name == "masks":
                changed = np.count_nonzero((ref > 0.5) != (result > 0.5))
                if changed:
                    raise ValueError(
                        f"PyTorch and ONNX results differ for masks. {changed} pixels "
                        "changed at the 0.5 cutoff. Keep using the PyTorch package."
                    )
                if np.allclose(ref, result, rtol=0, atol=1 / 255):
                    continue
            elif np.allclose(ref, result, rtol=1e-4, atol=1e-5):
                continue
            detail = f"maximum absolute difference {np.max(np.abs(ref - result)):.6g}"
        raise ValueError(
            f"PyTorch and ONNX results differ for {name} ({detail}). "
            "Check tracing, data-dependent branches and postprocessing."
        )


def export(root, cfg, mode, graph):
    try:
        import onnx
        import onnxruntime  # noqa: F401
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "Conversion needs PyTorch, ONNX and ONNX Runtime. Install the AI environment "
            f"and run Install-ONNX.cmd export. {exc}"
        ) from exc

    torch.set_num_threads(min(4, torch.get_num_threads()))
    module, model = load_model(root, cfg, "cpu")

    def check_input(image):
        # A NumPy hook cannot be traced. Accept it only if the deployment
        # normalization reproduces its tensor on every validation tile.
        if hasattr(module, "preprocess"):
            x = prepare_input(module, cfg, image.copy())
            default = prepare_input(None, cfg, image)
            if (
                x.shape != default.shape
                or x.dtype != default.dtype
                or not torch.allclose(x, default)
            ):
                raise ValueError(
                    "Custom preprocess differs from the configured RGB normalization. "
                    "Set input.scale, mean and std in config.json or move preprocessing into the network."
                )

    class Adapter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.network = model

        def forward(self, rgb):
            return unpack(module, cfg, mode, self.network(rgb))

    settings = settings_for(cfg, mode, hasattr(module, "postprocess"))
    instance = mode == "Instance"
    names = ["scores", "masks"] if instance else [settings["output"]["name"]]
    sample = np.random.default_rng(42).integers(256, size=(512, 512, 3), dtype=np.uint8)
    with torch.no_grad():
        check_input(sample)
        expected = predict(module, model, cfg, mode, "cpu", sample.copy())
        torch.onnx.export(
            Adapter().eval(),
            prepare_input(None, cfg, sample),
            str(graph),
            opset_version=17,
            input_names=["rgb"],
            output_names=names,
            dynamic_axes={name: {0: "instances"} for name in names}
            if instance
            else None,
            dynamo=False,
            external_data=False,
        )
        if any(p != graph for p in graph.parent.iterdir()):
            raise ValueError(
                "Export requires external weights. Only single-file graphs are supported."
            )
        onnx.checker.check_model(str(graph))
        config = dict(settings, checkpoint={"file": graph.name})
        engine = OnnxModel(graph.parent, config, mode, "cpu")
        compare(expected, engine(sample), names)
        for image in (np.zeros_like(sample), np.full_like(sample, 255)):
            check_input(image)
            compare(
                predict(module, model, cfg, mode, "cpu", image.copy()),
                engine(image),
                names,
            )
    return settings
