"""Single-file, single-input ONNX packages for the 512-pixel RGB pipeline."""

import cv2
import numpy as np


def probabilities(value):
    if not np.isfinite(value).all() or np.any(value < 0) or np.any(value > 1):
        raise ValueError(
            "Expected finite probabilities in [0, 1]. Check output activation."
        )
    return value


def semantic_map(output, spec):
    data = np.asarray(output, dtype=np.float32)
    if data.ndim == 4 and data.shape[0] == 1:
        data = data[0]
    if data.ndim == 2:
        data = data[None]
    if data.ndim != 3 or not all(data.shape) or not np.isfinite(data).all():
        raise ValueError(
            f"Expected finite semantic output [1,C,H,W], received {data.shape}"
        )
    if data.shape[1:] != (512, 512):
        if spec.get("resize") is not True:
            raise ValueError(
                f"Expected 512 × 512, received {data.shape}. Set output.resize to true to resize logits."
            )
        data = np.stack(
            [
                cv2.resize(band, (512, 512), interpolation=cv2.INTER_LINEAR)
                for band in data
            ]
        )
    activation = spec.get("activation", "sigmoid")
    if activation == "softmax":
        channel = spec.get("channel", 1)
        if len(data) < 2 or type(channel) is not int or not 0 <= channel < len(data):
            raise ValueError(
                "Softmax requires multiple channels and a valid output.channel"
            )
        exp = np.exp(data - data.max(axis=0))
        result = exp[channel] / exp.sum(axis=0)
    elif len(data) != 1:
        raise ValueError(
            "Expected one channel. For multiclass logits select softmax and a channel."
        )
    elif activation == "sigmoid":
        result = np.exp(-np.logaddexp(0.0, -data[0]))
    elif activation == "none":
        result = data[0]
    else:
        raise ValueError("Choose sigmoid, softmax or none")
    return probabilities(result)


def instance_maps(scores, masks):
    scores = np.asarray(scores, dtype=np.float32)
    masks = np.asarray(masks, dtype=np.float32)
    if scores.ndim == 2 and scores.shape[0] == 1:
        scores = scores[0]
    if masks.ndim in (4, 5) and masks.shape[0] == 1:
        masks = masks[0]
    if masks.ndim == 4 and masks.shape[1] == 1:
        masks = masks[:, 0]
    if scores.ndim != 1 or masks.shape != (len(scores), 512, 512):
        raise ValueError(
            f"Expected N scores and N full 512 × 512 probability masks, received {scores.shape} and {masks.shape}"
        )
    return probabilities(scores), probabilities(masks)


class OnnxModel:
    def __init__(self, root, cfg, mode, device):
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                "ONNX Runtime unavailable. Run Install-ONNX.cmd in the application folder."
            ) from exc
        source = cfg.get("input", {})
        if (
            source.get("size", [512, 512]) != [512, 512]
            or source.get("color_space", "RGB") != "RGB"
        ):
            raise ValueError("ONNX packages require 512 × 512 RGB input.")
        self.scale = float(source.get("scale", 255))
        self.mean = np.asarray(source.get("mean", [0] * 3), dtype=np.float32)
        self.std = np.asarray(source.get("std", [1] * 3), dtype=np.float32)
        if (
            self.mean.shape != (3,)
            or self.std.shape != (3,)
            or not np.isfinite(self.mean).all()
            or not np.isfinite(self.std).all()
            or (self.std <= 0).any()
            or not np.isfinite(self.scale)
            or self.scale <= 0
        ):
            raise ValueError(
                "Use a positive scale and three finite means and positive standard deviations."
            )
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        providers = ["CPUExecutionProvider"]
        if device != "cpu" and "CUDAExecutionProvider" in ort.get_available_providers():
            if hasattr(ort, "preload_dlls"):
                ort.preload_dlls()
            providers.insert(0, "CUDAExecutionProvider")
        path = root / cfg["checkpoint"]["file"]
        self.session = ort.InferenceSession(
            str(path), sess_options=options, providers=providers
        )
        self.device = (
            "cuda" if "CUDAExecutionProvider" in self.session.get_providers() else "cpu"
        )
        inputs = self.session.get_inputs()
        if len(inputs) != 1 or inputs[0].type != "tensor(float)":
            raise ValueError("Expected exactly one float32 RGB input.")
        shape = inputs[0].shape
        if len(shape) != 4 or any(
            isinstance(d, int) and d != n for d, n in zip(shape, (1, 3, 512, 512))
        ):
            raise ValueError(f"Expected ONNX input [1,3,512,512], received {shape}")
        self.input_name = inputs[0].name
        self.spec = cfg.get("output", {})
        self.instance = mode == "Instance"
        names = [item.name for item in self.session.get_outputs()]
        if self.instance:
            self.outputs = [self.spec.get(k, k) for k in ("scores", "masks")]
        else:
            self.outputs = [
                self.spec.get("name", names[0] if len(names) == 1 else None)
            ]
        if any(name not in names for name in self.outputs):
            raise ValueError(
                f"Set output names in config.json. Available ONNX outputs: {names}"
            )

    def __call__(self, image):
        normalized = (image.astype(np.float32) / self.scale - self.mean) / self.std
        batch = np.ascontiguousarray(
            normalized.transpose(2, 0, 1)[None], dtype=np.float32
        )
        if not np.isfinite(batch).all():
            raise ValueError("Non-finite ONNX input after normalization")
        outputs = self.session.run(self.outputs, {self.input_name: batch})
        if self.instance:
            return instance_maps(*outputs)
        return (semantic_map(outputs[0], self.spec),)
