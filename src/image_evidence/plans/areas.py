"""Areas of a floor plan picture, grown from seeds inside the walls.

Code decides every outline. A seed is a point: where a room's name is printed, or a user's tap. Each seed moves to the point of greatest clearance near it, then all areas
grow together by levels of clearance (distance to the nearest wall), from the deepest outward. So two
seeds in one open space meet at its narrowest point (a door, a passage) rather than half way, and a
small room's seed cannot be swallowed by a big neighbour. Enclosed spaces with no seed become
candidate areas, and the unlabelled space around the building (a setback) is left out.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np
from shapely.geometry import Polygon

from image_evidence.plans.walls import DEFAULT_PLAN_SETTINGS, Walls


@dataclass
class Seed:
    key: str              # a label's text or a tap's key
    x: float
    y: float
    source: str           # "label" or "tap"


@dataclass
class Area:
    key: str
    source: str           # "label", "tap" or "space" (an enclosed space with no seed)
    seed: tuple[int, int] | None
    outline: list[tuple[float, float]]
    area_px: int
    labels: list[str] = field(default_factory=list)   # every label whose seed ended in this area
    warnings: list[str] = field(default_factory=list)


@dataclass
class AreaResult:
    areas: list[Area]
    warnings: list[dict]   # {code, message}
    outside_px: int        # size of the space judged outside the building


def _spaces(walls: Walls, cfg: dict):
    free = (~walls.closed).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(free, 4)
    h, w = free.shape
    min_area = cfg["spaces"]["min_area"] * walls.wall_px ** 2
    keep = np.zeros(n, bool)
    for c in range(1, n):
        x, y, bw, bh, a = stats[c]
        if a >= min_area and x > 0 and y > 0 and x + bw < w and y + bh < h:
            keep[c] = True
    return free, lab, stats, keep


def _snap(dist: np.ndarray, region: np.ndarray, x: int, y: int, radius: int) -> tuple[int, int] | None:
    h, w = dist.shape
    y0, y1, x0, x1 = max(y - radius, 0), min(y + radius + 1, h), max(x - radius, 0), min(x + radius + 1, w)
    window = np.where(region[y0:y1, x0:x1], dist[y0:y1, x0:x1], -1)
    if window.max() <= 0:
        return None
    j = np.unravel_index(np.argmax(window), window.shape)
    return int(x0 + j[1]), int(y0 + j[0])


def _nearest(region: np.ndarray, x: int, y: int, radius: int) -> tuple[int, int] | None:
    """The space pixel nearest to (x, y) within radius: a label printed over a wall stroke still finds its room."""
    h, w = region.shape
    y0, y1, x0, x1 = max(y - radius, 0), min(y + radius + 1, h), max(x - radius, 0), min(x + radius + 1, w)
    ys, xs = np.nonzero(region[y0:y1, x0:x1])
    if len(xs) == 0:
        return None
    j = int(np.argmin((xs + x0 - x) ** 2 + (ys + y0 - y) ** 2))
    return int(xs[j] + x0), int(ys[j] + y0)


def _flood(labels: np.ndarray, region: np.ndarray, dist: np.ndarray) -> np.ndarray:
    kernel = np.ones((3, 3), np.uint8)
    for level in np.arange(np.floor(dist.max()), -1, -1.0):
        allowed = region & (dist >= level)
        while True:
            grown = cv2.dilate(labels, kernel)
            new = (labels == 0) & allowed & (grown > 0)
            if not new.any():
                break
            labels[new] = grown[new]
    return labels


def _outline(mask: np.ndarray, tolerance: float) -> list[tuple[float, float]]:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    biggest = max(contours, key=cv2.contourArea)
    pts = [(float(p[0][0]), float(p[0][1])) for p in biggest]
    if len(pts) < 3:
        return []
    poly = Polygon(pts).buffer(0).simplify(tolerance)
    if poly.geom_type != "Polygon":
        poly = max(poly.geoms, key=lambda g: g.area)
    return [(round(x, 1), round(y, 1)) for x, y in poly.exterior.coords[:-1]]


def grow_areas(walls: Walls, seeds: list[Seed], cfg: dict | None = None) -> AreaResult:
    """Grow one area per seed, plus one per enclosed space with no seed. `cfg`: the shape of
    `DEFAULT_PLAN_SETTINGS`."""
    cfg = cfg or DEFAULT_PLAN_SETTINGS
    free, lab, stats, keep = _spaces(walls, cfg)
    region = keep[lab]
    dist = cv2.distanceTransform(free, cv2.DIST_L2, 5)
    radius = int(round(cfg["seeds"]["snap_radius"] * walls.wall_px))
    warnings: list[dict] = []

    marks = np.zeros(free.shape, np.uint16)
    entries: list[dict] = []   # index i+1 in marks
    for seed in seeds:
        x, y = int(round(seed.x)), int(round(seed.y))
        near = _nearest(region, x, y, radius)
        point = None if near is None else _snap(dist, region & (lab == lab[near[1], near[0]]), x, y, radius)
        if point is None:
            warnings.append({"code": "seed_outside", "message": f"'{seed.key}' is not inside any space of the plan."})
            continue
        sx, sy = point
        owner = marks[sy, sx]
        if owner:
            entries[owner - 1]["labels"].append(seed.key)
            continue
        entries.append({"key": seed.key, "source": seed.source, "seed": (sx, sy), "labels": [seed.key]})
        marks[sy, sx] = len(entries)

    seeded_components = {int(lab[e["seed"][1], e["seed"][0]]) for e in entries}
    for c in np.where(keep)[0]:
        if int(c) in seeded_components:
            continue
        ys, xs = np.where(lab == c)
        j = int(np.argmax(dist[ys, xs]))
        entries.append({"key": "", "source": "space", "seed": (int(xs[j]), int(ys[j])), "labels": []})
        marks[ys[j], xs[j]] = len(entries)

    marks = _flood(marks, region, dist)
    tolerance = cfg["outline"]["simplify"] * walls.wall_px
    areas = []
    for i, e in enumerate(entries, start=1):
        mask = marks == i
        areas.append(Area(e["key"], e["source"], e["seed"], _outline(mask, tolerance), int(mask.sum()), e["labels"]))

    # The unlabelled space around the building: bigger than every labelled area, or a thin frame.
    largest_labelled = max((a.area_px for a in areas if a.source != "space"), default=0)
    outside_px = 0
    kept = []
    for a in areas:
        if a.source == "space" and a.outline:
            xs, ys = [p[0] for p in a.outline], [p[1] for p in a.outline]
            box = (max(xs) - min(xs) + 1) * (max(ys) - min(ys) + 1)
            if a.area_px > largest_labelled or a.area_px / box < cfg["spaces"]["outside_extent"]:
                outside_px += a.area_px
                continue
        kept.append(a)
    for a in kept:
        if len(a.labels) > 1:
            a.warnings.append("several_labels")
            warnings.append({"code": "several_labels", "message": f"{', '.join(a.labels)} fall in one area: an open plan, or a label in the wrong room."})
    return AreaResult(kept, warnings, outside_px)
