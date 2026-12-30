"""Read restricted PyTorch metadata, then optionally compare a trusted architecture."""

import json
import math
import pickle

from . import packages, storage
from .package_worker import build_model, checkpoint_state, connection


def metadata(value, depth=0):
    """Keep Lightning settings readable without returning tensors or Python objects."""
    if depth >= 12:
        return "(nested value omitted)"
    if isinstance(value, dict):
        return {str(k): metadata(v, depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [metadata(v, depth + 1) for v in value]
    if hasattr(value, "shape"):
        return f"Tensor {list(value.shape)} · {value.dtype}"
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    return str(value)


def resolve(source):
    if source.is_dir():
        source = source / "config.json"
    config = source.parent / "config.json"
    if source.name == "config.json":
        cfg = storage.read(source)
        if cfg.get("framework", "pytorch") != "pytorch":
            raise ValueError("Choose a PyTorch package or a .ckpt, .pt or .pth file.")
        name = cfg["checkpoint"]["file"]
        storage.check_name(name)
        source = source.parent / name
    else:
        # A loose file can be inspected even beside an unrelated or invalid config.
        try:
            cfg = storage.read(config)
            if cfg["checkpoint"]["file"] != source.name:
                cfg = {}
        except (OSError, ValueError, KeyError, TypeError):
            cfg = {}
    if source.suffix.lower() not in packages.WEIGHTS or not source.is_file():
        raise ValueError(f"Expected a .ckpt, .pt or .pth checkpoint. Check {source}")
    return source, cfg


def inspect_file(source, *, compare=False):
    """Worker only. Meta tensors expose shapes without materializing a CPU model's weights."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "Run Install-AI-CPU.cmd or Install-AI-CUDA.cmd to install PyTorch."
        ) from exc

    path, cfg = resolve(source)
    try:
        raw = torch.load(path, map_location="meta", weights_only=True)
    except pickle.UnpicklingError as exc:
        raise ValueError(
            "Restricted checkpoint reading failed. Export a plain state dictionary "
            "and simple hyperparameters in the trusted training environment. "
            + str(exc).splitlines()[0]
        ) from exc
    ck = cfg.get("checkpoint", {})
    warning = ""
    try:
        state, key = checkpoint_state(raw, ck)
    except ValueError as exc:
        # Even with an incorrect key or colliding prefix the raw names are useful.
        warning = f"{exc}. Showing automatically detected keys without prefix removal."
        state, key = checkpoint_state(raw, {})
    prefix = "" if warning else ck.get("remove_prefix", "")
    original = raw[key] if key else raw
    names = {name.removeprefix(prefix): name for name in original}
    saved = {k: v for k, v in state.items() if torch.is_tensor(v)}
    if not saved:
        raise ValueError("No named tensors found. Check checkpoint.state_dict_key.")
    expected = {}
    compared = compare and not warning
    if compared:
        torch.set_num_threads(min(4, torch.get_num_threads()))
        _, model = build_model(path.parent, cfg)
        expected = model.state_dict()
        expected = {k: v for k, v in expected.items() if torch.is_tensor(v)}
    rows = []
    for name in dict.fromkeys([*saved, *expected]):
        weight = saved.get(name)
        target = expected.get(name)
        found = list(weight.shape) if weight is not None else None
        wanted = list(target.shape) if target is not None else None
        if not compared:
            status = "Unchecked"
        elif found is None:
            status = "Missing"
        elif wanted is None:
            status = "Unexpected"
        elif found != wanted:
            status = "Shape mismatch"
        else:
            status = "Match"
        rows.append(
            dict(
                name=name,
                original=names.get(name),
                checkpoint=found,
                model=wanted,
                dtype=str(weight.dtype).removeprefix("torch.")
                if weight is not None
                else None,
                status=status,
            )
        )
    mode = next((m for m, t in packages.MODES.items() if t == cfg.get("task")), None)
    info = {
        k: metadata(raw[k])
        for k in (
            "epoch",
            "global_step",
            "pytorch-lightning_version",
            "hyper_parameters",
            "hparams",
            "hyperparameters",
            "hparams_name",
        )
        if k in raw and not torch.is_tensor(raw[k])
    }
    return dict(
        filename=path.name,
        key=key or "(root)",
        prefix=prefix,
        warning=warning,
        mode=mode,
        comparable=bool(mode and not warning and (path.parent / "model.py").is_file()),
        compared=compared,
        rows=rows,
        metadata=info,
        architecture=cfg.get("architecture"),
        elements=sum(t.numel() for t in saved.values()),
    )


def read_checkpoint(source):
    with connection(source, None, "cpu", inspection=False) as exchange:
        return json.loads(exchange())


def compare_snapshot(home, mode, root):
    packages.verify(home, mode, root, approved=False)
    with connection(root, mode, "cpu", inspection=True) as exchange:
        report = json.loads(exchange())
    packages.verify(home, mode, root, approved=False)
    return report
