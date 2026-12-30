"""One spawned process per custom model job. Exchange numeric buffers or JSON."""

import importlib
import io
import json
import multiprocessing
import os
import sys
import types
from contextlib import contextmanager

import numpy as np

from .semantic import output_settings


def build_model(root, cfg):
    import torch

    # Support both "from .layers ..." and existing "from layers ..." scripts.
    package = types.ModuleType("_panel_model")
    package.__path__ = [str(root)]
    sys.modules[package.__name__] = package
    sys.path.insert(0, str(root))
    module = importlib.import_module("_panel_model.model")
    arch = cfg["architecture"]
    factory = getattr(module, arch.get("factory", "build_model"))
    model = factory(arch.get("parameters", {}))
    if not isinstance(model, torch.nn.Module):
        raise TypeError("build_model must return torch.nn.Module")
    return module, model


def checkpoint_state(state, ck):
    """Use exactly the same key and prefix rules for inspection and loading."""
    if not isinstance(state, dict):
        raise ValueError("Expected a PyTorch state dictionary or Lightning checkpoint.")
    key = ck.get("state_dict_key", "auto")
    if key == "auto":
        key = next(
            (
                k
                for k in ("state_dict", "model_state_dict", "model")
                if isinstance(state.get(k), dict)
            ),
            None,
        )
    if key:
        if key not in state:
            raise ValueError(f"Checkpoint is missing key {key}")
        state = state[key]
    if not isinstance(state, dict) or not all(isinstance(k, str) for k in state):
        raise ValueError("Expected a state dictionary with named tensors.")
    prefix = ck.get("remove_prefix", "")
    if prefix:
        stripped = {k.removeprefix(prefix): v for k, v in state.items()}
        if len(stripped) != len(state):
            raise ValueError("Prefix removal produced duplicate keys")
        state = stripped
    return state, key


def load_model(root, cfg, device):
    import torch

    module, model = build_model(root, cfg)
    ck = cfg["checkpoint"]
    raw = torch.load(root / ck["file"], map_location="cpu", weights_only=True)
    state, _ = checkpoint_state(raw, ck)
    model.load_state_dict(state, strict=True)
    return module, model.eval().to(device)


def prepare_input(module, cfg, image):
    import torch

    spec = cfg.get("input", {})
    if hasattr(module, "preprocess"):
        x = module.preprocess(image, cfg)
    else:
        if (
            spec.get("size", [512, 512]) != [512, 512]
            or spec.get("color_space", "RGB") != "RGB"
        ):
            raise ValueError("Default preprocessing expects 512 × 512 RGB")
        x = torch.from_numpy(image).permute(2, 0, 1).float()
        mean = torch.tensor(spec.get("mean", [0] * 3), dtype=torch.float32).reshape(
            3, 1, 1
        )
        std = torch.tensor(spec.get("std", [1] * 3), dtype=torch.float32).reshape(
            3, 1, 1
        )
        scale = float(spec.get("scale", 255))
        if (
            not np.isfinite(scale)
            or scale <= 0
            or (std <= 0).any()
            or not torch.isfinite(std).all()
        ):
            raise ValueError(
                "Scale and standard deviations must be finite and positive"
            )
        x = (x / scale - mean) / std
    x = torch.as_tensor(x)
    if x.ndim == 3:
        x = x.unsqueeze(0)
    if x.ndim != 4 or x.shape[0] != 1 or not torch.isfinite(x).all():
        raise ValueError("Expected finite CHW or 1×C×H×W input")
    return x


def unpack(module, cfg, mode, output):
    """Select the same model tensors for inference and ONNX tracing."""
    if hasattr(module, "postprocess"):
        output = module.postprocess(output, cfg)
    if mode == "Instance":
        if isinstance(output, (list, tuple)):
            output = output[0]
        return output["scores"], output["masks"]
    if not hasattr(module, "postprocess"):
        if isinstance(output, dict):
            return output["logits"]
        if hasattr(output, "logits"):
            return output.logits
    return output


def predict(module, model, cfg, mode, device, image):
    import torch

    x = prepare_input(module, cfg, image)
    output = unpack(module, cfg, mode, model(x.to(device)))
    if mode == "Instance":
        scores, masks = (torch.as_tensor(t).float() for t in output)
        if masks.ndim == 4 and masks.shape[1] == 1:
            masks = masks[:, 0]
        if scores.ndim != 1 or masks.shape != (len(scores), 512, 512):
            raise ValueError("Expected N scores and N × 512 × 512 masks")
        result = (scores, masks)
    else:
        y = torch.as_tensor(output).float()
        if not torch.isfinite(y).all():
            raise ValueError("Non-finite semantic output")
        if y.ndim == 2:
            y = y[None, None]
        elif y.ndim == 3:
            y = y[None]
        if y.ndim != 4 or y.shape[0] != 1 or not all(y.shape):
            raise ValueError(
                f"Expected one semantic tensor [1,C,H,W], received {tuple(y.shape)}"
            )
        spec = cfg.get("output", {})
        if hasattr(module, "postprocess"):
            # Hooks already apply activation and resizing, but may return both classes.
            spec = {"activation": "none", "channel": spec.get("channel", 1)}
        activation, channel = output_settings(y.shape[1], spec)
        if activation == "none" and ((y < 0).any() or (y > 1).any()):
            raise ValueError(
                "Expected probabilities in [0, 1]. Use softmax for two logits."
            )
        if y.shape[-2:] != (512, 512):
            if not spec.get("resize", False):
                raise ValueError(
                    f"Expected 512 × 512 output, received {tuple(y.shape)}. Enable resize for lower-resolution logits."
                )
            y = torch.nn.functional.interpolate(
                y, (512, 512), mode="bilinear", align_corners=False
            )
        if activation == "softmax":
            y = y.softmax(1)
        elif activation == "sigmoid":
            y = y.sigmoid()
        result = (y[0, channel],)
    for value in result:
        if not torch.isfinite(value).all() or (value < 0).any() or (value > 1).any():
            raise ValueError("Expected finite probabilities between 0 and 1")
    return [v.cpu().numpy() for v in result]


def worker(conn, root, mode, device, export_to, inspection):
    sys.dont_write_bytecode = True
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    try:
        if inspection is not None:
            from .checkpoint import inspect_file

            result = inspect_file(root, compare=inspection)
            conn.send_bytes(b"OK" + json.dumps(result, allow_nan=False).encode())
            return
        cfg = json.loads((root / "config.json").read_text(encoding="utf8"))
        if export_to is not None:
            from .onnx_export import export

            settings = export(root, cfg, mode, export_to)
            conn.send_bytes(b"OK" + json.dumps(settings).encode())
        elif cfg.get("framework") == "onnx":
            from .onnx_model import OnnxModel

            engine = OnnxModel(root, cfg, mode, device)
            serve(conn, engine, engine.device)
        else:
            import torch

            device = device or ("cuda" if torch.cuda.is_available() else "cpu")
            if device == "cpu":
                torch.set_num_threads(min(4, torch.get_num_threads()))
            module, model = load_model(root, cfg, device)
            with torch.inference_mode():
                serve(
                    conn,
                    lambda image: predict(module, model, cfg, mode, device, image),
                    device,
                )
    except Exception as exc:
        conn.send_bytes(f"Error in {root.name} · {type(exc).__name__}: {exc}".encode())
    finally:
        conn.close()


def serve(conn, predict_tile, device):
    predict_tile(np.zeros((512, 512, 3), np.uint8))
    conn.send_bytes(b"OK" + device.encode())
    while data := conn.recv_bytes():
        image = np.frombuffer(data, np.uint8).reshape(512, 512, 3).copy()
        values = predict_tile(image)
        buf = io.BytesIO()
        np.savez(buf, *values)
        conn.send_bytes(b"OK" + buf.getvalue())


@contextmanager
def connection(root, mode, device, export_to=None, *, inspection=None):
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    proc = ctx.Process(
        target=worker, args=(child, root, mode, device, export_to, inspection)
    )
    proc.start()
    child.close()

    def exchange(tile=None):
        try:
            if tile is not None:
                parent.send_bytes(tile.tobytes())
            if not parent.poll(300):
                raise RuntimeError("Model worker timed out after five minutes.")
            message = parent.recv_bytes()
        except (EOFError, OSError) as exc:
            raise RuntimeError(
                "Model worker stopped unexpectedly. Check available memory and dependencies."
            ) from exc
        if not message.startswith(b"OK"):
            raise RuntimeError(message.decode(errors="replace"))
        if tile is None:
            return message[2:].decode()
        with np.load(io.BytesIO(message[2:]), allow_pickle=False) as data:
            return tuple(data[k] for k in data.files)

    try:
        yield exchange
    finally:
        try:
            parent.send_bytes(b"")
        except OSError:
            pass
        parent.close()
        proc.join(3)
        if proc.is_alive():
            proc.terminate()
            proc.join()


@contextmanager
def session(root, mode, device):
    with connection(root, mode, device) as exchange:
        yield exchange, exchange()


def export_graph(root, mode, path):
    with connection(root, mode, "cpu", path) as exchange:
        return json.loads(exchange())
