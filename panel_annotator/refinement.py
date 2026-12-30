"""Transient SAM predictions and polygon previews in original image coordinates."""

from dataclasses import dataclass
from heapq import heappop, heappush

import cv2
import numpy as np

from . import inference, storage


def simplify(points, *, tolerance=0, count=None):
    """Simplify a closed contour from its original points each time."""
    if count is None:
        if tolerance <= 0 or len(points) < 3:
            return points
        contour = np.asarray(points, np.float32)
        return (
            cv2.approxPolyDP(contour, tolerance, True)
            .reshape(-1, 2)
            .astype(points.dtype)
        )
    if count < 3:
        raise ValueError("Keep at least three vertices.")
    if count >= len(points):
        return points
    # Remove the smallest remaining triangle, updating only its neighbours.
    # Ties retain contour order. Stale heap entries are cheap to discard.
    n = len(points)
    before = [(i - 1) % n for i in range(n)]
    after = [(i + 1) % n for i in range(n)]
    coords = points.tolist()
    queue = []

    def enqueue(i):
        a, b = before[i], after[i]
        x, y = coords[i]
        u, v = coords[a]
        w, z = coords[b]
        heappush(queue, (abs((u - x) * (z - y) - (v - y) * (w - x)), i, a, b))

    for i in range(n):
        enqueue(i)
    while n > count:
        _, i, a, b = heappop(queue)
        if before[i] != a or after[i] != b:
            continue
        before[i] = -1
        before[b], after[a] = a, b
        enqueue(a)
        enqueue(b)
        n -= 1
    return points[np.array(before) != -1]


@dataclass
class Candidate:
    points: np.ndarray
    score: float
    logits: np.ndarray


@dataclass
class Preview:
    clicks: tuple
    candidates: list[Candidate]
    selected: int = 0

    @property
    def choice(self):
        return self.candidates[self.selected] if self.candidates else None


class PanelSession:
    """One SAM embedding. Only compact contours and decoder logits survive a click."""

    def __init__(self, predictor, rgb, panel=None):
        self.predictor = predictor
        h, w = rgb.shape[:2]
        # Bound SAM's three upsampled masks on large photographs.
        if max(h, w) > 2048:
            factor = 2048 / max(h, w)
            rgb = cv2.resize(
                rgb,
                (max(1, round(w * factor)), max(1, round(h * factor))),
                interpolation=cv2.INTER_AREA,
            )
        self.h, self.w = rgb.shape[:2]
        self.scale = np.array([self.w / w, self.h / h])
        predictor.set_image(rgb)
        self.seed = None
        if panel is not None:
            # Original SAM pads the resized encoder input on the right and bottom.
            ih, iw = predictor.input_size
            xy = panel * [iw / w, ih / h] / 4
            self.seed = np.full((1, 256, 256), -5, np.float32)
            cv2.fillPoly(self.seed[0], [np.rint(xy).astype(np.int32)], 5)

    def predict(self, clicks=(), previous=None):
        coords = labels = None
        if clicks:
            points = np.asarray(clicks)
            coords, labels = points[:, :2] * self.scale, points[:, 2].astype(np.int32)
        elif self.seed is None:
            coords, labels = inference.sam_prompts(self.w, self.h)
        masks, scores, logits = self.predictor.predict(
            point_coords=coords,
            point_labels=labels,
            mask_input=previous.logits if previous else self.seed,
            multimask_output=True,
        )
        candidates = []
        for i, (mask, score) in enumerate(zip(masks, scores)):
            contours, _ = cv2.findContours(
                mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            if not contours:
                continue
            contour = max(contours, key=cv2.contourArea)
            if not cv2.contourArea(contour):
                continue
            xy = np.rint(contour.reshape(-1, 2) / self.scale).astype(np.int32)
            candidates.append(Candidate(xy, float(score), logits[i : i + 1].copy()))
        candidates.sort(key=lambda c: c.score, reverse=True)
        return Preview(clicks, candidates)


def start_session(home, common, folder, im, options, seed, report):
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "Install the AI packages in this interpreter before running SAM."
        ) from exc

    storage.bind_original(folder, im)
    storage.cache_project_models(home, common, options)
    rgb = inference.image(folder / "images" / im["filename"])
    panel = inference.panel_of(im) if seed else None

    def prepare(device):
        report(f"Encoding panel with {options['sam'][0]} on {device.upper()}…")
        with torch.inference_mode():
            predictor = inference.sam_predictor(options["sam"], device)
            session = PanelSession(predictor, rgb, panel)
            return session, session.predict()

    if torch.cuda.is_available():
        try:
            return prepare("cuda")
        except torch.cuda.OutOfMemoryError:
            pass
        torch.cuda.empty_cache()
    return prepare("cpu")
