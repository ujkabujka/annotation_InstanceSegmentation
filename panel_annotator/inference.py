"""CPU and CUDA adapters. All geometry leaves this module in original pixels."""

from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from threading import Event

import cv2
import numpy as np
import psutil

from .storage import bind_original, dump, validate


class InferenceStopped(Exception):
    pass


@dataclass(frozen=True)
class TilePlan:
    filename: str
    width: int
    height: int
    rotation: int
    preview: np.ndarray
    panel: tuple
    rectangles: tuple


class JobControl:
    def __init__(self, report, show_plan=None, tile_status=None):
        self.show_plan = show_plan
        self.tile_status = tile_status
        self.report = report
        self.active = Event()
        self.active.set()
        self.stopped = Event()

    def preview(self, im, rgb, panel):
        if self.show_plan is None:
            return
        self.check()
        h, w = rgb.shape[:2]
        scale = min(1, 1024 / max(w, h))
        size = max(1, round(w * scale)), max(1, round(h * scale))
        small = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
        self.show_plan(
            TilePlan(
                im["filename"],
                w,
                h,
                im.get("rotation", 270 if w > h else 0),
                small,
                tuple(map(tuple, panel.tolist())),
                tuple(tile_rectangles(rgb.shape, panel)),
            )
        )

    def stop(self):
        self.stopped.set()
        self.active.set()

    def check(self):
        self.active.wait()
        if self.stopped.is_set():
            raise InferenceStopped()

    def __call__(self, text):
        self.check()
        self.report(text)


def hardware():
    ram = psutil.virtual_memory().available / 2**30
    try:
        import torch

        gpu = torch.cuda.mem_get_info()[0] / 2**30 if torch.cuda.is_available() else 0
    except (ImportError, OSError, RuntimeError):
        return f"{ram:.1f} GB free RAM · PyTorch unavailable for SAM", []
    sizes = ["vit_b"]
    if gpu >= 6 and ram >= 6:
        sizes.insert(0, "vit_l")
    if gpu >= 10 and ram >= 10:
        sizes.insert(0, "vit_h")
    device = f"CUDA · {gpu:.1f} GB free VRAM" if gpu else "CPU"
    return f"{device} · {ram:.1f} GB free RAM", sizes


def image(path):
    bgr = cv2.imdecode(
        np.fromfile(path, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    )
    if bgr is None:
        raise ValueError(f"Cannot decode {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def region(points, label):
    x, y = np.asarray(points).reshape(-1, 2).T
    return dict(
        shape_attributes=dict(
            name="polygon", all_points_x=x.tolist(), all_points_y=y.tolist()
        ),
        region_attributes=dict(type=label),
    )


def panel_of(im):
    for r in im["regions"]:
        if r["region_attributes"]["type"] == "panel":
            s = r["shape_attributes"]
            return np.array(list(zip(s["all_points_x"], s["all_points_y"])), np.int32)
    return None


def starts(n):
    last = max(0, n - 512)
    return [*range(0, last, 384), last]


def tile_rectangles(shape, panel):
    """Native (x, y, width, height) for both inference and the preview."""
    height, width = shape[:2]
    x, y, w, h = cv2.boundingRect(panel)
    for j in starts(h):
        for i in starts(w):
            a = min(x + i, max(0, width - 512))
            b = min(y + j, max(0, height - 512))
            yield a, b, min(512, width - a), min(512, height - b)


def tiles(rgb, panel, progress=None):
    for index, (x, y, w, h) in enumerate(tile_rectangles(rgb.shape, panel)):
        if progress:
            progress(index, True)
        crop = rgb[y : y + h, x : x + w]
        yield (
            x,
            y,
            h,
            w,
            cv2.copyMakeBorder(crop, 0, 512 - h, 0, 512 - w, cv2.BORDER_REPLICATE),
        )
        # Only a fully consumed tile counts, including all detections and blending.
        if progress:
            progress(index + 1, False)


def reconstruct(rgb, panel, predict, *, threshold=None, progress=None):
    """Flush rows once no later tile can contribute to them. Keep full precision
    through blending and emit a byte mask when probabilities aren't requested.
    """
    height, width = rgb.shape[:2]
    output = np.zeros((height, width), np.float32 if threshold is None else np.uint8)
    total = np.zeros((min(512, height), width), np.float32)
    weights = np.zeros_like(total)
    edge = np.hanning(512).astype(np.float32)
    window = np.maximum(0.01, np.outer(edge, edge))

    def flush(rows):
        data = total[:rows]
        np.divide(data, weights[:rows], out=data, where=weights[:rows] > 0)
        output[top : top + rows] = data if threshold is None else data >= threshold
        if rows < len(total):
            for buffer in (total, weights):
                buffer[:-rows] = buffer[rows:]
                buffer[-rows:] = 0

    top = None
    for x, y, h, w, tile in tiles(rgb, panel, progress):
        if top is not None and y != top:
            flush(y - top)
        top = y
        p = predict(tile)
        if p.shape != (512, 512) or not np.isfinite(p).all():
            raise ValueError("Expected one finite probability map per tile")
        total[:h, x : x + w] += p[:h, :w] * window[:h, :w]
        weights[:h, x : x + w] += window[:h, :w]
    if top is not None:
        flush(min(len(total), height - top))
    return output


def contours(mask, panel, offset=(0, 0)):
    found, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=offset
    )
    for c in found:
        m = cv2.moments(c)
        if not m["m00"]:
            continue
        center = (m["m10"] / m["m00"], m["m01"] / m["m00"])
        if cv2.pointPolygonTest(panel, center, False) >= 0:
            yield region(
                cv2.approxPolyDP(c, min(1.0, 0.005 * cv2.arcLength(c, True)), True),
                "hole",
            )


def unet(out_channels=1):
    from torch import cat, nn

    def block(a, b):
        return nn.Sequential(
            nn.Conv2d(a, b, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(b, b, 3, padding=1),
            nn.ReLU(),
        )

    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.down = nn.ModuleList([block(3, 32), block(32, 64), block(64, 128)])
            self.pool = nn.MaxPool2d(2)
            self.middle = block(128, 256)
            self.up = nn.ModuleList(
                nn.ConvTranspose2d(i * 2, i, 2, 2) for i in (128, 64, 32)
            )
            self.decode = nn.ModuleList(block(i * 2, i) for i in (128, 64, 32))
            self.head = nn.Conv2d(32, out_channels, 1)

        def forward(self, x):
            skips = []
            for layer in self.down:
                skips.append(layer(x))
                x = self.pool(skips[-1])
            x = self.middle(x)
            for layer, decoder, skip in zip(self.up, self.decode, reversed(skips)):
                x = decoder(cat([layer(x), skip], 1))
            return self.head(x)

    return UNet()


def load(model_from_state, path, device):
    import torch

    try:
        weights = torch.load(path, map_location="cpu", weights_only=True)
        state = weights.get("state_dict", weights)
        model = model_from_state(state)
        model.load_state_dict(state, strict=True)
    except Exception as exc:
        raise RuntimeError(
            f"Could not load {path}. Check the checkpoint architecture and file. {exc}"
        ) from exc
    return model.eval().to(device)


def unet_from_state(state):
    channels = state["head.weight"].shape[0]
    if channels not in (1, 2):
        raise ValueError("The built-in U-Net requires one or two output channels.")
    return unet(channels)


def unet_probabilities(logits):
    # The built-in network ends in a bare convolution, unlike custom packages.
    if logits.shape[1] == 2:
        return logits.softmax(1)[0, 1]
    return logits[0, 0].sigmoid()


def sam_predictor(sam, device):
    try:
        from segment_anything import SamPredictor, sam_model_registry
    except ImportError as exc:
        raise RuntimeError(
            "Install the AI packages in this interpreter before running SAM."
        ) from exc

    size, path = sam
    return SamPredictor(load(lambda _: sam_model_registry[size](), path, device))


def sam_prompts(w, h):
    prompts = np.array(
        [
            [0.5, 0.5],
            [0.4, 0.35],
            [0.6, 0.35],
            [0.4, 0.65],
            [0.6, 0.65],
            [0.03, 0.03],
            [0.97, 0.03],
            [0.03, 0.97],
            [0.97, 0.97],
        ]
    ) * [w, h]
    return prompts, np.array([1] * 5 + [0] * 4)


def sam_polygon(predictor, rgb):
    h, w = rgb.shape[:2]
    prompts, labels = sam_prompts(w, h)
    predictor.set_image(rgb)
    masks, scores, _ = predictor.predict(point_coords=prompts, point_labels=labels)
    best = None
    rank = 0
    for mask, score in zip(masks, scores):
        cs, _ = cv2.findContours(
            mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not cs:
            continue
        c = max(cs, key=cv2.contourArea)
        area = cv2.contourArea(c)
        if (
            not 0.15 * h * w < area < 0.98 * h * w
            or cv2.pointPolygonTest(c, (w / 2, h / 2), False) < 0
        ):
            continue
        # Reject a narrow tab above a broad, nearly level top edge.
        x, y, width, height = cv2.boundingRect(c)
        rows = np.flatnonzero(
            mask[y : y + height, x : x + width].sum(axis=1) > 0.55 * width
        )
        if rows.size and 0 < rows[0] < height * 0.25:
            top = y + int(rows[0])
            if mask[y:top, x : x + width].sum(axis=1).max() < 0.3 * width:
                c[:, 0, 1] = np.maximum(c[:, 0, 1], top)
        quality = score * area / (width * height)
        if quality > max(0.45, rank):
            best = region(
                cv2.approxPolyDP(c, max(1, max(h, w) * 0.0008), True), "panel"
            )
            rank = quality
    return best


def stitch_masks(candidates):
    """Match masks in common tile pixels, allowing at most one member per tile."""
    groups = []
    for _, tile, box, mask in sorted(candidates, key=lambda item: -item[0]):
        x, y, x2, y2 = box
        best = None
        best_iou = 0.55
        for index, (tiles_seen, rect, merged) in enumerate(groups):
            a, b, a2, b2 = rect
            if tile in tiles_seen or x >= a2 or y >= b2 or x2 <= a or y2 <= b:
                continue
            for other in tiles_seen:
                left, top = max(tile[0], other[0]), max(tile[1], other[1])
                right, bottom = min(tile[2], other[2]), min(tile[3], other[3])
                if left >= right or top >= bottom:
                    continue

                def visible(bounds, arr):
                    u, v, r, d = bounds
                    if u >= right or v >= bottom or r <= left or d <= top:
                        return 0
                    return cv2.countNonZero(
                        arr[max(0, top - v) : bottom - v, max(0, left - u) : right - u]
                    )

                sx, sy = max(left, x, a), max(top, y, b)
                ex, ey = min(right, x2, a2), min(bottom, y2, b2)
                if ex <= sx or ey <= sy:
                    continue
                overlap = cv2.countNonZero(
                    mask[sy - y : ey - y, sx - x : ex - x]
                    & merged[sy - b : ey - b, sx - a : ex - a]
                )
                if not overlap:
                    continue
                union = visible(box, mask) + visible(rect, merged) - overlap
                iou = overlap / union
                if iou > best_iou:
                    best_iou = iou
                    best = index
        if best is None:
            groups.append(({tile}, box, mask))
            continue
        seen, (a, b, a2, b2), old = groups[best]
        left, t, r, d = min(x, a), min(y, b), max(x2, a2), max(y2, b2)
        out = np.zeros((d - t, r - left), np.uint8)
        out[b - t : b2 - t, a - left : a2 - left] = old
        out[y - t : y2 - t, x - left : x2 - left] |= mask
        groups[best] = (seen | {tile}, (left, t, r, d), out)
    return groups


def instance_regions(rgb, panel, model, tensor, threshold, progress=None):
    def detect(tile):
        result = model([tensor(tile)])[0]
        for score, mask in zip(result["scores"], result["masks"]):
            if score.item() >= threshold:
                yield score.item(), (mask[0] > 0.5).byte().cpu().numpy()

    return merge_instances(rgb, panel, detect, progress)


def merge_instances(rgb, panel, detect, progress=None):
    candidates = []
    for x, y, h, w, tile in tiles(rgb, panel, progress):
        for score, mask in detect(tile):
            binary = mask[:h, :w]
            a, b, m, n = cv2.boundingRect(binary)
            if not m or not n:
                continue
            candidates.append(
                (
                    score,
                    (x, y, x + w, y + h),
                    (x + a, y + b, x + a + m, y + b + n),
                    binary[b : b + n, a : a + m].copy(),
                )
            )
    regions = []
    for _, (x, y, _, _), mask in stitch_masks(candidates):
        regions.extend(contours(mask, panel, (x, y)))
    return regions


def run(folder, project, report, device=None, *, checkpoint=True):
    opts = project["options"]
    images = project["images"]
    package = Path(opts.get("model") or "").name == "config.json"
    needs_sam = any(panel_of(i) is None and not i.get("attempted") for i in images)
    worker_device = device
    context = nullcontext()
    if needs_sam or not package:
        import torch

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        context = torch.inference_mode()

    def batch(stage, process):
        nonlocal current
        for i, im in enumerate(images):
            current = f"{stage}   {i + 1} / {len(images)}"
            if isinstance(report, JobControl) and report.show_plan:
                report.show_plan(None)
            report(current)
            process(im)
            if isinstance(report, JobControl):
                report.check()
            if checkpoint:
                dump(folder / "project.json", project)

    current = ""

    def tile_progress(done, active):
        if active:
            report(f"{current}   ·   Tile {done + 1}")
        if isinstance(report, JobControl):
            if report.tile_status:
                report.tile_status(done, active)
            if not active:
                report.check()

    def rgb(im):
        bind_original(folder, im)
        return image(folder / "images" / im["filename"])

    with context:
        if needs_sam:
            predictor = sam_predictor(opts["sam"], device)

            def detect(im):
                if panel_of(im) is not None or im.get("attempted"):
                    return
                result = sam_polygon(predictor, rgb(im))
                if result:
                    im.pop("review", None)
                    im["regions"].append(result)
                    im["approved"] = False
                im["attempted"] = True

            batch("Panel detection", detect)
            del predictor
        missing = any(panel_of(i) is None for i in images)
        if opts["mode"] == "Panel only":
            return "Use Edit panel to draw the missing panels." if missing else ""
        if missing:
            return "Draw the missing panels to start hole detection."
        if not any(
            not im["processed"] and im.get("pending_holes", True) for im in images
        ):
            return ""
        instance = opts["mode"] == "Instance"
        if package:
            from . import packages
            from .package_worker import session

            root = Path(opts["model"]).parent
            packages.verify(folder.parent.parent, opts["mode"], root)
            with session(root, opts["mode"], worker_device) as (infer, used):

                def detect(tile):
                    scores, masks = infer(tile)
                    for score, mask in zip(scores, masks):
                        if score >= opts["threshold"]:
                            yield float(score), (mask > 0.5).astype(np.uint8)

                def regions(rgb, panel):
                    if instance:
                        return merge_instances(rgb, panel, detect, tile_progress)
                    return semantic_regions(
                        rgb,
                        panel,
                        lambda tile: infer(tile)[0],
                        opts["threshold"],
                        tile_progress,
                    )

                batch(
                    f"Custom hole detection · {used.upper()}",
                    lambda im: apply_holes(im, rgb, regions, opts, report),
                )
            return ""
        if instance:
            from torchvision.models.detection import maskrcnn_resnet50_fpn

            def build(_):
                return maskrcnn_resnet50_fpn(
                    weights=None,
                    weights_backbone=None,
                    num_classes=2,
                    min_size=512,
                    max_size=512,
                )
        else:
            build = unet_from_state
        model = load(build, opts["model"], device)

        def tensor(tile):
            return torch.from_numpy(tile).permute(2, 0, 1).to(device).float() / 255

        def predict(tile):
            return unet_probabilities(model(tensor(tile)[None])).cpu().numpy()

        def regions(image, panel):
            if instance:
                return instance_regions(
                    image, panel, model, tensor, opts["threshold"], tile_progress
                )
            return semantic_regions(
                image, panel, predict, opts["threshold"], tile_progress
            )

        batch("Hole detection", lambda im: apply_holes(im, rgb, regions, opts, report))
    return ""


def semantic_regions(rgb, panel, predict, threshold, progress=None):
    mask = reconstruct(rgb, panel, predict, threshold=threshold, progress=progress)
    return list(contours(mask, panel))


def apply_holes(im, rgb, regions, opts, report=None):
    if im["processed"] or not im.get("pending_holes", True):
        return
    pixels, panel = rgb(im), panel_of(im)
    if isinstance(report, JobControl):
        report.preview(im, pixels, panel)
    rs = regions(pixels, panel)
    im.pop("review", None)
    im["hole_model"] = dict(mode=opts["mode"], model=opts["model"])
    im["regions"].extend(rs)
    im.update(processed=True, pending_holes=False, approved=False)


def run_selected(folder, project, report, options, indices, device=None):
    """Stage explicit inference separately. Keep unrelated layers and save only on success."""
    staged = deepcopy(project)
    panel_only = options["mode"] == "Panel only"
    selected = [staged["images"][i] for i in indices]
    for im in selected:
        if panel_only:
            im["regions"] = [
                r for r in im["regions"] if r["region_attributes"]["type"] != "panel"
            ]
            im["attempted"] = False
        else:
            if panel_of(im) is None:
                raise ValueError(f"Draw or detect the panel first: {im['filename']}")
            im["regions"] = [
                r for r in im["regions"] if r["region_attributes"]["type"] == "panel"
            ]
            im.update(processed=False, pending_holes=True)
    groups = {}
    use_previous = options.get("reuse_models", False)
    for im in selected:
        source = im.get("hole_model", options) if use_previous else options
        groups.setdefault((source["mode"], source.get("model")), []).append(im)
    for (mode, model), images in groups.items():
        run(
            folder,
            dict(staged, images=images, options=dict(options, mode=mode, model=model)),
            report,
            device,
            checkpoint=False,
        )
    if isinstance(report, JobControl):
        report.check()
    failures = []
    updated = 0
    for i, im in zip(indices, selected):
        if panel_only and panel_of(im) is None:
            staged["images"][i] = project["images"][i]
            failures.append(im["filename"])
            continue
        validate(im)
        im.pop("review", None)
        im["approved"] = False
        updated += 1
    if updated:
        staged["status"] = "In review"
        if panel_only:
            staged["options"]["sam"] = options["sam"]
        else:
            staged["options"]["threshold"] = options["threshold"]
            if not use_previous:
                staged["last_holes"] = options
        dump(folder / "before-inference.json", project)
        dump(folder / "project.json", staged)
    if failures:
        return (
            f"No reliable panel for {len(failures)} image(s). Existing annotations retained. Check: "
            + ", ".join(failures[:5])
        )
    return ""
