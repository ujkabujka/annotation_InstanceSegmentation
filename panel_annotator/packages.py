"""Discover packages without imports. Pin exact, locally tested versions."""

import hashlib
import json
import os
import shutil
import stat
import tempfile
from pathlib import Path

from . import storage as db

MODES = {"Semantic": "semantic_segmentation", "Instance": "instance_segmentation"}
WEIGHTS = {".ckpt", ".pt", ".pth"}


def discover(root):
    for mode in MODES:
        parent = root / "Models" / "Holes" / mode
        for path in sorted(parent.glob("*/config.json")):
            if not path.parent.name.startswith("."):
                yield mode, path.parent


def tested(home):
    for marker in sorted((home / "Approved").glob("*.json")):
        try:
            record = db.read(marker)
            mode, name = record["mode"], record["name"]
            db.check_name(name)
            config = home / "Packages" / marker.stem / name / "config.json"
            if mode in MODES and config.is_file():
                yield f"Holes/{mode}/Custom", config
        except (ValueError, TypeError, KeyError, OSError):
            continue


def files(root):
    """Reject links, including Windows junctions. Only deploy Python and JSON."""
    for path in sorted(root.iterdir()):
        if (
            path.is_symlink()
            or getattr(path.lstat(), "st_file_attributes", 0)
            & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise ValueError(f"Remove links from the package: {path.name}")
        if path.name.startswith(".") or path.name == "__pycache__":
            continue
        if path.is_dir():
            yield from files(path)
        elif path.is_file() and path.suffix.lower() in {".py", ".json"}:
            yield path


def manifest(root, mode):
    cfg = db.read(root / "config.json")
    framework = cfg.get("framework", "pytorch")
    if cfg["task"] != MODES[mode] or framework not in ("pytorch", "onnx"):
        raise ValueError(f"Expected a PyTorch or ONNX {mode} package.")
    onnx = framework == "onnx"
    if not onnx and (
        cfg["architecture"].get("script", "model.py") != "model.py"
        or not (root / "model.py").is_file()
    ):
        raise ValueError("Package requires model.py with build_model(parameters).")
    name = cfg["checkpoint"]["file"]
    db.check_name(name)
    weight = root / name
    if (
        weight.suffix.lower() not in ({".onnx"} if onnx else WEIGHTS)
        or weight.is_symlink()
        or not weight.is_file()
        or not weight.stat().st_size
    ):
        raise ValueError(
            f"Missing, empty or incompatible {framework} model file: {name}"
        )
    entries = [*files(root), weight]
    if onnx and any(p.suffix.lower() == ".py" for p in entries):
        raise ValueError(
            "Remove Python scripts from the ONNX package. Only config.json and the graph are needed."
        )
    return {p.relative_to(root).as_posix(): db.digest(p) for p in entries}


def fingerprint(entries):
    return hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()


def copy_files(source, dest, names):
    for name in names:
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, target)


def destination(root, mode, name):
    db.check_name(name)
    if name.startswith(".") or name.casefold() in {
        f.split("/")[-1].casefold() for f in db.FAMILIES
    }:
        raise ValueError(
            "Choose a visible, unique package name outside the built-in folders."
        )
    dest = root / "Models" / "Holes" / mode / name
    if dest.exists():
        raise ValueError("This package already exists. Use a new version name.")
    return dest


def create(root, mode, name, script, weight, settings, helpers=None):
    dest = destination(root, mode, name)
    parent = dest.parent
    onnx = weight.suffix.lower() == ".onnx"
    if not onnx:
        if not script.strip():
            raise ValueError("Paste your model.py script first.")
        compile(script, "model.py", "exec")
    if weight.suffix.lower() not in WEIGHTS | {".onnx"} or not weight.is_file():
        raise ValueError("Select a .ckpt, .pth, .pt or .onnx model.")
    if onnx and (script.strip() or helpers):
        raise ValueError("ONNX packages do not use Python scripts or helper folders.")
    cfg = dict(
        settings, name=name, framework="onnx" if onnx else "pytorch", task=MODES[mode]
    )
    if onnx:
        cfg.pop("architecture", None)
        cfg["checkpoint"] = {"file": weight.name}
    else:
        cfg["checkpoint"] = dict(cfg["checkpoint"], file=weight.name)
    if helpers:
        if not helpers.is_dir() or parent.resolve().is_relative_to(helpers.resolve()):
            raise ValueError(
                "Select a separate directory containing only model source files."
            )
        names = [
            p.relative_to(helpers)
            for p in files(helpers)
            if p.relative_to(helpers).as_posix().lower()
            not in {"model.py", "config.json"}
        ]
    with tempfile.TemporaryDirectory(dir=parent, prefix=".creating-") as temp:
        staged = Path(temp) / name
        staged.mkdir()
        if helpers:
            copy_files(helpers, staged, names)
        if not onnx:
            (staged / "model.py").write_text(script, encoding="utf8")
        db.dump(staged / "config.json", cfg)
        shutil.copyfile(weight, staged / weight.name)
        entries = manifest(staged, mode)
        if entries[weight.name] != db.digest(weight):
            raise OSError("Checkpoint copy verification failed.")
        staged.rename(dest)
    return dest


def snapshot(home, mode, source):
    db.check_name(source.name)
    entries = manifest(source, mode)
    key = fingerprint(entries)
    base = home / "Packages"
    base.mkdir(parents=True, exist_ok=True)
    target = base / key / source.name
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=base) as temp:
            stage = Path(temp) / source.name
            copy_files(source, stage, entries)
            if manifest(stage, mode) != entries:
                raise OSError("Package changed during copy. Refresh and retry.")
            target.parent.mkdir(exist_ok=True)
            stage.rename(target)
    verify(home, mode, target, approved=False)
    return target


def verify(home, mode, root, *, approved=True):
    key = root.parent.name
    if (
        root.parent.parent != home / "Packages"
        or root.resolve() != home.resolve() / "Packages" / key / root.name
    ):
        raise ValueError("Select a package in Models and use Test Model first.")
    if approved:
        marker = home / "Approved" / f"{key}.json"
        if not marker.is_file() or db.read(marker) != {"mode": mode, "name": root.name}:
            raise ValueError("This package needs approval. Use Models → Test Model.")
    entries = manifest(root, mode)
    if fingerprint(entries) != key:
        raise ValueError("Cached package changed. Restore it or test the new version.")
    # No untracked modules, bytecode or native extensions in an executable cache.
    for parent, dirs, names in os.walk(root):
        for name in dirs + names:
            path = Path(parent) / name
            if path.is_symlink() or (
                not path.is_dir() and path.relative_to(root).as_posix() not in entries
            ):
                raise ValueError(f"Unexpected cached file: {name}")


def test_model(home, mode, root, device=None):
    from .package_worker import session

    verify(home, mode, root, approved=False)
    with session(root, mode, device) as (_, used):
        pass
    verify(home, mode, root, approved=False)
    db.dump(
        home / "Approved" / f"{root.parent.name}.json", dict(mode=mode, name=root.name)
    )
    return used


def prepare_conversion(home, source, target, name):
    if not (source / "config.json").is_file():
        raise ValueError(
            "Select a package folder containing config.json, model.py and its checkpoint."
        )
    if home.resolve().is_relative_to(source.resolve()):
        raise ValueError(
            "Select a dedicated model folder outside the application's parent directories."
        )
    cfg = db.read(source / "config.json")
    if cfg.get("framework", "pytorch") != "pytorch":
        raise ValueError("Select a PyTorch package with model.py and a checkpoint.")
    mode = next((m for m, task in MODES.items() if task == cfg.get("task")), None)
    if not mode:
        raise ValueError(
            "Expected semantic_segmentation or instance_segmentation in config.json."
        )
    dest = destination(target, mode, name)
    if dest.resolve().is_relative_to(source.resolve()):
        raise ValueError("Choose a destination outside the source package.")
    return mode, snapshot(home, mode, source), dest


def convert(home, mode, root, target, name, report):
    from .package_worker import export_graph

    destination(target, mode, name)
    verify(home, mode, root, approved=False)
    if db.read(root / "config.json").get("framework", "pytorch") != "pytorch":
        raise ValueError("Only PyTorch packages can be converted.")
    with tempfile.TemporaryDirectory(dir=home, prefix=".export-") as temp:
        report("Exporting on CPU and comparing PyTorch with ONNX Runtime…")
        graph = Path(temp) / "model.onnx"
        settings = export_graph(root, mode, graph)
        verify(home, mode, root, approved=False)
        report("Saving verified ONNX package…")
        return create(target, mode, name, "", graph, settings)
