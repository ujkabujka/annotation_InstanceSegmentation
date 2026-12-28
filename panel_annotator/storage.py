"""Local projects and recoverable, immutable publication revisions."""

import getpass
import hashlib
import json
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


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf8", dir=path.parent, delete=False
    ) as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def models(root):
    for family in FAMILIES:
        folder = root / "Models" / family
        folder.mkdir(parents=True, exist_ok=True)
        for p in sorted(folder.rglob("*")):
            if p.is_file() and p.suffix.lower() in {".pth", ".pt"} and p.stat().st_size:
                yield family, p


def setup(root):
    # Never recreate a missing share or disconnected mount point on startup.
    if not root.is_dir():
        raise OSError(f"Folder unavailable: {root}")
    for name in ["Projects", "Configuration"]:
        (root / name).mkdir(exist_ok=True)
    found = list(models(root))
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
                    regions=[],
                    approved=False,
                    processed=False,
                    changes=0,
                )
            )
        dump(folder / "project.json", project)
        if common:
            reserve(common, project)
    except Exception:
        shutil.rmtree(folder)
        raise
    return folder


def via(project):
    result = {}
    for im in project["images"]:
        key = im["filename"] + str(im["size"])
        result[key] = {k: im[k] for k in ("filename", "size", "regions")}
        result[key]["file_attributes"] = {}
    return result


def validate(im):
    if sum(r["region_attributes"]["type"] == "panel" for r in im["regions"]) != 1:
        raise ValueError("Draw one panel polygon first.")
    for r in im["regions"]:
        s = r["shape_attributes"]
        if not r["region_attributes"]["type"]:
            raise ValueError("Unclassified shape")
        if s["name"] == "polygon":
            x, y = s["all_points_x"], s["all_points_y"]
            if (
                len(x) < 3
                or len(x) != len(y)
                or not sum(x[i - 1] * v - y[i - 1] * x[i] for i, v in enumerate(y))
            ):
                raise ValueError("Polygon has no area.")
        elif min(s.get("r", 1), s.get("rx", 1), s.get("ry", 1)) <= 0:
            raise ValueError("Invalid radius.")


def publish(folder, common, project):
    for im in project["images"]:
        validate(im)
        if not im["approved"]:
            raise ValueError("Approve every image before finishing.")
    remote = reserve(common, project)
    images = remote / "images"
    images.mkdir(exist_ok=True)
    checks = {}
    for im in project["images"]:
        name = im["filename"]
        src = folder / "images" / name
        dst = images / name
        checks[name] = digest(src)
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

    if options["mode"] != "Panel only":
        options["model"] = pin(options["model"])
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
        regions = []
        for r in record["regions"]:
            s = r["shape_attributes"]
            label = str(r["region_attributes"].get("type", "hole"))
            if label in ("1", "2", "3"):
                label = "panel" if label == "3" else "hole"
            if label != "panel" and label not in categories:
                categories.append(label)
            if s["name"] == "rect":
                x, y = s["x"], s["y"]
                a, b = x + s["width"], y + s["height"]
                r = region([(x, y), (a, y), (a, b), (x, b)], label)
            elif s["name"] not in ("polygon", "circle", "ellipse") or (
                label == "panel" and s["name"] != "polygon"
            ):
                raise ValueError("Unsupported region shape")
            else:
                r = dict(shape_attributes=s, region_attributes={"type": label})
            regions.append(r)
        validate({"regions": regions})
        updates.append((im, regions))
    if not updates:
        raise ValueError("No image filename and byte-size keys matched.")
    for im, regions in updates:
        im.update(regions=regions, approved=False, processed=True)
    project.update(locked=True, categories=categories, status="In review")
    return len(updates)
