"""Local projects and recoverable, immutable publication revisions."""

import getpass
import hashlib
import json
import logging
import math
import os
import re
import shutil
import tempfile
import uuid
from datetime import datetime
from pathlib import Path

from PySide6.QtGui import QImageReader

FAMILIES = (
    "Panel/SAM/vit_b",
    "Panel/SAM/vit_l",
    "Panel/SAM/vit_h",
    "Holes/Semantic/UNet",
    "Holes/Semantic/SegFormer",
    "Holes/Instance/StarDist",
    "Holes/Instance/MaskRCNN",
)
IMAGE_TYPES = {".jpg", ".jpeg", ".png"}
HOME = (
    Path(os.environ.get("LOCALAPPDATA", Path.home() / ".local" / "share"))
    / "PanelAnnotator"
)


def _compact(value):
    return json.dumps(
        value, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode("utf8")


def _project_chunks(project, cache):
    """Serialize metadata every time. Reuse inactive region lists between edits.

    Geometry edits replace the list. In-place project-wide category renames
    explicitly clear this editor's cache before saving.
    """
    meta = {k: v for k, v in project.items() if k != "images"}
    yield _compact(meta)[:-1]
    yield b',"images":[' if meta else b'"images":['
    for i, im in enumerate(project["images"]):
        if i:
            yield b","
        regions = im["regions"]
        key = (id(regions), im["changes"], len(regions))
        if i == project["index"] or i not in cache or cache[i][0] != key:
            cache[i] = (key, _compact(regions))
        attributes = {k: v for k, v in im.items() if k != "regions"}
        yield _compact(attributes)[:-1]
        yield b',"regions":' if attributes else b'"regions":'
        yield cache[i][1]
        yield b"}"
    yield b"]}"


def dump(path, data, cache=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False)
    try:
        with temp as f:
            if cache is not None:
                f.writelines(_project_chunks(data, cache))
            elif path.name in ("project.json", "before-inference.json"):
                f.write(_compact(data))
            else:
                f.write(
                    json.dumps(
                        data, ensure_ascii=False, indent=2, allow_nan=False
                    ).encode("utf8")
                )
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp.name, path)
    except Exception:
        Path(temp.name).unlink(missing_ok=True)
        raise


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def models(root):
    for family in FAMILIES:
        folder = root / "Models" / family
        folder.mkdir(parents=True, exist_ok=True)
        for p in sorted(folder.rglob("*")):
            if p.is_file() and p.suffix.lower() in {".pth", ".pt"} and p.stat().st_size:
                yield family, p


def ensure_examples(root):
    """Seed reference files outside both discovery trees, never copying any weights."""
    bundled = Path(__file__).resolve().parent.parent / "examples"
    for mode, name, checkpoint, helpers in (
        ("Semantic", "ExampleUNet", "demo.ckpt", ("model.py", "layers/blocks.py")),
        ("Instance", "ExampleMaskRCNN", "detector.ckpt", ("model.py",)),
        ("Semantic", "ONNXSemantic", "model.onnx", ()),
        ("Instance", "ONNXInstance", "model.onnx", ()),
    ):
        source = bundled / name
        dest = root / "Models" / "Examples" / mode / name
        try:
            for filename in (
                "README.md",
                "config.json",
                *helpers,
                checkpoint,
            ):
                target = dest / filename
                if target.exists():
                    continue
                if not target.parent.resolve().is_relative_to(root.resolve()):
                    raise OSError(
                        f"Example path points outside common folder: {target}"
                    )
                target.parent.mkdir(parents=True, exist_ok=True)
                data = (
                    b"" if filename == checkpoint else (source / filename).read_bytes()
                )
                try:
                    with target.open("xb") as stream:
                        stream.write(data)
                except FileExistsError:
                    # A second workstation may have just created it.
                    continue
        except OSError as exc:
            # Read-only model shares should still be usable for annotation.
            logging.warning("Cannot populate example %s: %s", name, exc)


def setup(root):
    # Never recreate a missing share or disconnected mount point on startup.
    if not root.is_dir():
        raise OSError(f"Folder unavailable: {root}")
    for name in ["Projects", "Configuration"]:
        (root / name).mkdir(exist_ok=True)
    found = list(models(root))
    ensure_examples(root)
    with tempfile.NamedTemporaryFile(dir=root / "Projects"):
        pass
    return found


def import_model(source, family, home=HOME):
    if (
        family not in FAMILIES
        or source.suffix.lower() not in {".pth", ".pt"}
        or not source.stat().st_size
    ):
        raise ValueError("Choose a nonempty .pth or .pt checkpoint.")
    dest = home / "Models" / family / source.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as src, dest.open("xb") as out:
        try:
            shutil.copyfileobj(src, out)
        except Exception:
            out.close()
            dest.unlink()
            raise
    return dest


def default_rotation(size):
    """Angles are stored counterclockwise. Turn landscape images clockwise."""
    return 270 if size.width() > size.height() else 0


def files(folder):
    return sorted(
        p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_TYPES
    )


def check_name(name):
    if (
        not name.strip()
        or name != name.strip()
        or name.endswith(".")
        or len(name) > 100
        or re.search(r'[<>:"/\\|?*\x00-\x1f]', name)
        or re.fullmatch(
            r"CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³]",
            name.split(".")[0].rstrip(),
            re.IGNORECASE,
        )
    ):
        raise ValueError("Enter a valid Windows project name (up to 100 characters).")


def digest(path):
    with path.open("rb") as f:
        checksum = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            checksum.update(block)
        return checksum.hexdigest()


def reserve(common, project):
    name = project.get("shared_name", project["name"])
    check_name(name)
    path = common / "Projects" / name
    marker = path / "reservation.json"
    try:
        path.mkdir()
    except FileExistsError:
        if not marker.is_file() or read(marker)["id"] != project["id"]:
            raise ValueError("Project name already reserved. Choose a different name.")
    else:
        dump(marker, {"id": project["id"], "owner": project["owner"]})
    return path


def create(home, common, name, source, options):
    check_name(name)
    base = home / "Projects"
    base.mkdir(parents=True, exist_ok=True)
    if any(x.name.casefold() == name.casefold() for x in base.iterdir()):
        raise ValueError("This project already exists locally.")
    paths = files(source)
    if not paths:
        raise ValueError("Choose a folder containing JPG or PNG images.")
    cache_project_models(home, common, options)
    project = dict(
        id=uuid.uuid4().hex,
        name=name,
        owner=getpass.getuser(),
        options=options,
        images=[],
        categories=["hole", "natural"],
        status="In review",
        index=0,
        locked=False,
        created=datetime.now().isoformat(timespec="seconds"),
    )
    folder = base / name
    folder.mkdir()
    try:
        (folder / "images").mkdir()
        for src in paths:
            dst = folder / "images" / src.name
            shutil.copyfile(src, dst)
            reader = QImageReader(str(dst))
            if not reader.canRead() or not reader.size().isValid():
                raise ValueError(f"Unreadable image: {src.name}")
            project["images"].append(
                dict(
                    filename=src.name,
                    size=dst.stat().st_size,
                    sha256=digest(dst),
                    width=reader.size().width(),
                    height=reader.size().height(),
                    rotation=default_rotation(reader.size()),
                    **(
                        {"pending_holes": True}
                        if options.get("mode") in ("Semantic", "Instance")
                        else {}
                    ),
                    regions=[],
                    approved=False,
                    processed=False,
                    changes=0,
                )
            )
        dump(folder / "project.json", project)
        if common:
            try:
                reserve(common, project)
            except OSError:
                if common.is_dir():
                    raise
                # A share can go offline during the local copy.
                project["provisional"] = True
            else:
                project["destination"] = str(common)
            dump(folder / "project.json", project)
    except Exception:
        shutil.rmtree(folder)
        raise
    return folder


def via(project):
    result = {}
    for im in project["images"]:
        key = im["filename"] + str(im["size"])
        result[key] = {k: im[k] for k in ("filename", "size", "regions")}
        result[key]["file_attributes"] = im.get("file_attributes", {})
    return result


def bind_original(folder, im):
    """Older projects can establish a baseline only from their existing local copy."""
    path = folder / "images" / im["filename"]
    if path.stat().st_size != im["size"]:
        raise ValueError(f"Original size changed: {path.name}. Restore the original.")
    actual = digest(path)
    if im.get("sha256", actual) != actual:
        raise ValueError(
            f"Original content changed: {path.name}. Restore the original."
        )
    im["sha256"] = actual
    if "width" not in im:
        size = QImageReader(str(path)).size()
        if not size.isValid():
            raise ValueError(f"Cannot decode {path.name}")
        im.update(width=size.width(), height=size.height())
    return actual


def validate(im, *, require_panel=True):
    def number(v):
        if type(v) not in (float, int) or not math.isfinite(v):
            raise ValueError("Expected finite numeric coordinates.")
        return v

    panels = 0
    for r in im["regions"]:
        s = r["shape_attributes"]
        label = r["region_attributes"]["type"]
        if not isinstance(label, str) or not label.strip():
            raise ValueError("Unclassified shape")
        if label == "panel":
            panels += 1
            if s["name"] != "polygon":
                raise ValueError("Panel must be a polygon.")
        if s["name"] == "polygon":
            x, y = s["all_points_x"], s["all_points_y"]
            if (
                not isinstance(x, list)
                or not isinstance(y, list)
                or len(x) != len(y)
                or len(x) < 3
            ):
                raise ValueError("Polygon needs three or more paired coordinates.")
            for v in x + y:
                number(v)
            if not sum(x[i - 1] * v - y[i - 1] * x[i] for i, v in enumerate(y)):
                raise ValueError("Polygon has no area.")
            bounds = min(x), min(y), max(x), max(y)
        elif s["name"] in ("circle", "ellipse"):
            cx, cy = number(s.get("cx")), number(s.get("cy"))
            if s["name"] == "circle":
                dx = dy = number(s.get("r"))
            else:
                rx, ry = number(s.get("rx")), number(s.get("ry"))
                if min(rx, ry) <= 0:
                    raise ValueError("Invalid radius.")
                angle = number(s.get("theta", 0))
                a, b = math.cos(angle), math.sin(angle)
                dx, dy = math.hypot(rx * a, ry * b), math.hypot(rx * b, ry * a)
            if min(dx, dy) <= 0:
                raise ValueError("Invalid radius.")
            bounds = cx - dx, cy - dy, cx + dx, cy + dy
        else:
            raise ValueError("Unsupported shape")
        if "width" in im and (
            min(bounds[:2]) < 0 or bounds[2] > im["width"] or bounds[3] > im["height"]
        ):
            raise ValueError("Shape must fit inside image.")
    if panels > 1 or (require_panel and panels != 1):
        raise ValueError("Draw one panel polygon first.")


def reviewable(im, categories=None):
    validate(im)
    if categories is not None:
        for region in im["regions"]:
            label = region["region_attributes"]["type"]
            if label != "panel" and label not in categories:
                raise ValueError(f"Unknown category: {label}")
    if im.get("pending_holes") and not im["processed"]:
        raise ValueError(
            "Hole detection incomplete. Run pending or explicitly switch to manual review."
        )


def publish(folder, common, project):
    for im in project["images"]:
        reviewable(im, project["categories"])
        if not im["approved"]:
            raise ValueError("Approve every image before finishing.")
    if project.get("destination") and Path(project["destination"]) != common:
        raise ValueError(
            "Reconnect the original project destination: " + project["destination"]
        )
    checks = {im["filename"]: bind_original(folder, im) for im in project["images"]}
    remote = reserve(common, project)
    images = remote / "images"
    images.mkdir(exist_ok=True)
    for im in project["images"]:
        name = im["filename"]
        src = folder / "images" / name
        dst = images / name
        if not dst.exists():
            temp = images / (uuid.uuid4().hex + ".part")
            shutil.copyfile(src, temp)
            if digest(temp) != checks[name]:
                raise OSError("Image verification failed.")
            temp.rename(dst)
        if digest(dst) != checks[name]:
            raise OSError(f"Remote image differs: {name}")
    rev = uuid.uuid4().hex
    out = remote / "revisions" / rev
    out.mkdir(parents=True)
    payload = {
        "via_annotations.json": via(project),
        "summary.json": {
            "author": getpass.getuser(),
            "date": datetime.now().isoformat(),
            "images": checks,
            "categories": project["categories"],
            "changes": {i["filename"]: i["changes"] for i in project["images"]},
        },
    }
    for name, data in payload.items():
        dump(out / name, data)
        if read(out / name) != data:
            raise OSError("Annotation verification failed.")
    dump(
        remote / "current.json",
        {"revision": rev, "annotations": f"revisions/{rev}/via_annotations.json"},
    )


def cache_project_models(home, common, options):
    """Pin selected shared weights to verified local files for disconnected use."""
    if not common or options.get("mode", "Manual") == "Manual":
        return

    def pin(path):
        source = Path(path)
        if not source.is_relative_to(common / "Models"):
            return path
        rel = source.relative_to(common / "Models")
        checksum = digest(source)
        dest = home / "Models" / rel.parent / checksum / rel.name
        if dest.exists() and digest(dest) == checksum:
            return str(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as temp:
            with source.open("rb") as f:
                shutil.copyfileobj(f, temp)
        candidate = Path(temp.name)
        if digest(candidate) != checksum:
            raise OSError("Model transfer failed verification.")
        candidate.replace(dest)
        return str(dest)

    if options["mode"] != "Panel only" and options.get("model"):
        options["model"] = pin(options["model"])
    if options.get("sam"):
        options["sam"] = [options["sam"][0], pin(options["sam"][1])]


def import_via(data, project):
    """Stage matching VIA 2 records before changing any local image."""
    from .inference import region

    records = data.get("_via_img_metadata", data)
    updates = []
    categories = project["categories"].copy()
    for im in project["images"]:
        key = im["filename"] + str(im["size"])
        if key not in records:
            continue
        if im["regions"]:
            raise ValueError(
                "Import into an empty manual project to preserve existing work."
            )
        record = records[key]
        file_attributes = record.get("file_attributes", {})
        if not isinstance(file_attributes, dict):
            raise ValueError(f"{im['filename']}: Invalid file attributes")
        regions = []
        for r in record["regions"]:
            s = r["shape_attributes"]
            attributes = r["region_attributes"]
            label = attributes.get("type", "hole")
            if type(label) is int:
                label = str(label)
            if not isinstance(label, str) or not label.strip():
                raise ValueError(f"{im['filename']}: Invalid category")
            if label in ("1", "2", "3"):
                label = "panel" if label == "3" else "hole"
            if label != "panel" and label not in categories:
                categories.append(label)
            if s["name"] == "rect":
                x, y = s["x"], s["y"]
                if s["width"] <= 0 or s["height"] <= 0:
                    raise ValueError(f"{im['filename']}: Invalid rectangle")
                a, b = x + s["width"], y + s["height"]
                r = region([(x, y), (a, y), (a, b), (x, b)], label)
            elif s["name"] not in ("polygon", "circle", "ellipse") or (
                label == "panel" and s["name"] != "polygon"
            ):
                raise ValueError("Unsupported region shape")
            else:
                r = dict(shape_attributes=s)
            r["region_attributes"] = dict(attributes, type=label)
            regions.append(r)
        try:
            validate(dict(im, regions=regions), require_panel=False)
            json.dumps([file_attributes, regions], allow_nan=False)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{im['filename']}: {exc}") from exc
        updates.append((im, regions, file_attributes))
    if not updates:
        raise ValueError("No image filename and byte-size keys matched.")
    for im, regions, file_attributes in updates:
        im.update(
            regions=regions,
            file_attributes=file_attributes,
            approved=False,
            processed=True,
        )
    project.update(locked=True, categories=categories, status="In review")
    return len(updates)
