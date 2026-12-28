"""Where to look in a step picture: the part of the already rendered view that holds the step's new parts.

Nothing is rendered again. The camera is fixed for the whole booklet, so the new parts' boxes can be projected into
each picture and the picture cropped around them. That also finds parts hidden from a view: the crop then shows the
surface in front of them, never empty background. All boxes are (left, top, right, bottom) in render pixels.
"""

import math

import numpy as np

MIN_GAIN = 1.3  # a close-up must draw things at least this much larger than the whole-model picture, or is not worth it
MAX_GAIN = 3.0  # and no larger than this, so enough of the model stays in view to see where the parts go
MAX_UPSCALE = 1.25  # page pixels per render pixel: beyond this the picture turns soft
CONTEXT = 0.3  # of the new parts' larger side, added on every side
CONTEXT_LDU = 60  # ... and at least this much (3 studs)
MIN_SPAN_LDU = 200  # the smallest region shown, 10 studs, so one 1x1 is not a close-up of a single brick


def project(points: np.ndarray, camera: tuple[np.ndarray, np.ndarray], fov: float, size: int) -> np.ndarray:
    """LDraw points to pixel positions in a square render of side `size` from `camera` = (position, target)."""
    position, target = camera
    forward = (target - position) / np.linalg.norm(target - position)
    right = np.cross(forward, (0.0, -1.0, 0.0))  # -y is up in LDraw
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    rel = np.asarray(points, float) - position
    focal = size / 2 / math.tan(math.radians(fov / 2))
    return size / 2 + focal * np.stack((rel @ right, -(rel @ up)), 1) / (rel @ forward)[:, None]


def pixels_per_ldu(camera: tuple[np.ndarray, np.ndarray], fov: float, size: int) -> float:
    return size / 2 / math.tan(math.radians(fov / 2)) / float(np.linalg.norm(camera[1] - camera[0]))


def region(points: np.ndarray, ink: tuple[int, int, int, int], ppu: float) -> tuple[float, float, float, float] | None:
    """The box that should stay in view: the projected new parts with context around them, cut to what is drawn.

    None when that leaves nothing (the parts do not project onto the picture).
    """
    lo, hi = points.min(0), points.max(0)
    pad = max(CONTEXT * float(max(hi - lo)), CONTEXT_LDU * ppu)
    lo, hi = lo - pad, hi + pad
    short = np.maximum(MIN_SPAN_LDU * ppu - (hi - lo), 0) / 2
    lo, hi = np.maximum(lo - short, ink[:2]), np.minimum(hi + short, ink[2:])
    return (*map(float, lo), *map(float, hi)) if (hi > lo).all() else None


def _place(centre: float, side: float, lo: float, hi: float) -> float:
    """Left (or top) edge of a window `side` long: centred on `centre`, slid to stay inside lo..hi where it fits."""
    if side >= hi - lo:
        return (lo + hi - side) / 2
    return min(max(centre - side / 2, lo), hi - side)


def frame(regions: list, inks: list[tuple[int, int, int, int]], area: tuple[int, int], whole_scale: float, gap: int = 8):
    """Crop windows for one step's views, all the same size so the views share one scale.

    `regions` are the boxes from `region`, one per view, `inks` the drawn box of each view, `area` the room the two
    pictures have on the page and `whole_scale` the scale the whole-model pictures get. Returns (scale, side by side,
    windows), or None when a close-up would not be at least MIN_GAIN larger: draw the whole model.
    """
    if any(r is None for r in regions):
        return None
    need_w = max(r[2] - r[0] for r in regions)
    need_h = max(r[3] - r[1] for r in regions)
    n = len(regions)
    width, height = area
    beside = min((width - gap * (n - 1)) / n / need_w, height / need_h)
    stacked = min(width / need_w, (height - gap * (n - 1)) / n / need_h)
    scale = min(max(beside, stacked), whole_scale * MAX_GAIN, MAX_UPSCALE)
    if scale < whole_scale * MIN_GAIN:
        return None
    side_by_side = beside >= stacked
    slot = ((width - gap * (n - 1)) / n, height) if side_by_side else (width, (height - gap * (n - 1)) / n)
    # fill the slot, but not with blank paper beyond the model
    w = max(need_w, min(slot[0] / scale, max(i[2] - i[0] for i in inks)))
    h = max(need_h, min(slot[1] / scale, max(i[3] - i[1] for i in inks)))
    size = math.ceil(w), math.ceil(h)  # whole pixels, the same in every view
    windows = []
    for r, ink in zip(regions, inks):
        left = _place((r[0] + r[2]) / 2, w, ink[0], ink[2])
        top = _place((r[1] + r[3]) / 2, h, ink[1], ink[3])
        left, top = math.floor(left), math.floor(top)
        windows.append((left, top, left + size[0], top + size[1]))
    return scale, side_by_side, windows
