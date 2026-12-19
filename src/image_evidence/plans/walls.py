"""Walls of a floor plan picture, as a mask.

Plans draw walls as two parallel strokes with white between them, or as solid line work. Text,
dimension lines and furniture are single strokes, so a wall is found where two dark strokes run
parallel at a wall's thickness apart for a while, and the band between them is filled. The most
common distance between such pairs is the picture's wall thickness (`wall_px`); every other size in
the settings (`DEFAULT_PLAN_SETTINGS`) is a multiple of it, so the same settings hold for a scan at
another resolution.

Openings (doors, windows, a bay that opens into a hall) are then closed by joining collinear wall
segments across gaps up to `max_gap` x wall_px, horizontally and vertically.
"""

import copy
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Walls:
    dark: np.ndarray      # bool, line work
    walls: np.ndarray     # bool, walls as found
    closed: np.ndarray    # bool, walls with openings closed
    wall_px: int          # measured wall thickness


# Tuned on a few plans drawn with walls as two thin strokes about 14 px apart; check them on your plans.
DEFAULT_PLAN_SETTINGS: dict = {
    # A pixel darker than this (0-255 grey) is line work. Scans are anti-aliased: strokes are mid-grey.
    "threshold": {"dark_level": 215},
    # A wall is two parallel strokes pair_min_px..pair_max_px apart that run together for at least
    # min_run x wall_px, or solid line work at least solid x wall_px thick (filled walls, columns).
    # Pair distances within pair_spread_px of the most common one count as walls.
    "walls": {"pair_min_px": 6, "pair_max_px": 30, "pair_spread_px": 4, "min_run": 1.8, "solid": 0.5},
    # Collinear wall ends closer than max_gap x wall_px are joined across the gap (doors, windows, the
    # opening between two rooms that line up with their walls); a segment must be at least min_segment
    # x wall_px long to be extended.
    "openings": {"max_gap": 9.5, "min_segment": 2.2},
    # Enclosed spaces smaller than min_area x wall_px squared are noise. An unlabelled space is outside
    # the building (the setback around it) when it is larger than every labelled area, or fills less
    # than outside_extent of its bounding box.
    "spaces": {"min_area": 2.0, "outside_extent": 0.5},
    # A seed moves to the point of greatest clearance within snap_radius x wall_px.
    "seeds": {"snap_radius": 2.2},
    # Outline simplification tolerance (x wall_px). Outlines are in the picture's pixels.
    "outline": {"simplify": 0.25},
}


def settings() -> dict:
    """The default plan settings (a copy of `DEFAULT_PLAN_SETTINGS`)."""
    return copy.deepcopy(DEFAULT_PLAN_SETTINGS)


def _rect(w: int, h: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_RECT, (max(1, int(w)), max(1, int(h))))


def _shift(a: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """out[y, x] = a[y + dy, x + dx], zero outside."""
    out = np.zeros_like(a)
    h, w = a.shape
    out[max(-dy, 0):h - max(dy, 0), max(-dx, 0):w - max(dx, 0)] = a[max(dy, 0):h - max(-dy, 0), max(dx, 0):w - max(-dx, 0)]
    return out


def _pairs(dark: np.ndarray, d: int, run: int, horizontal: bool) -> np.ndarray:
    """Pixels where a dark stroke has another `d` px below (or right), sustained for `run` px."""
    both = dark & (_shift(dark, d, 0) if horizontal else _shift(dark, 0, d))
    kernel = _rect(run, 1) if horizontal else _rect(1, run)
    return cv2.morphologyEx(both.astype(np.uint8), cv2.MORPH_OPEN, kernel) > 0


def measure_wall_px(dark: np.ndarray, cfg: dict) -> int:
    """The most common distance between long parallel stroke pairs."""
    w = cfg["walls"]
    votes = {}
    for d in range(w["pair_min_px"], w["pair_max_px"] + 1):
        run = max(20, int(2.2 * d))
        votes[d] = int(_pairs(dark, d, run, True).sum() + _pairs(dark, d, run, False).sum())
    return max(votes, key=votes.get)


def find_walls(gray: np.ndarray, cfg: dict | None = None) -> Walls:
    """The walls of a grayscale plan picture (uint8, 0-255). `cfg`: the shape of `DEFAULT_PLAN_SETTINGS`."""
    cfg = cfg or DEFAULT_PLAN_SETTINGS
    dark = gray < cfg["threshold"]["dark_level"]
    wall_px = measure_wall_px(dark, cfg)
    w = cfg["walls"]
    run = int(round(w["min_run"] * wall_px))
    walls = np.zeros_like(dark)
    lo, hi = max(w["pair_min_px"], wall_px - w["pair_spread_px"]), wall_px + w["pair_spread_px"]
    for horizontal in (True, False):
        for d in range(lo, hi + 1):
            pairs = _pairs(dark, d, run, horizontal).astype(np.uint8)
            band = np.ones((d + 1, 1) if horizontal else (1, d + 1), np.uint8)
            walls |= cv2.dilate(pairs, band, anchor=(0, d) if horizontal else (d, 0)) > 0
    solid = int(round(w["solid"] * wall_px))
    walls |= cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_OPEN, _rect(solid, solid)) > 0
    return Walls(dark, walls, close_openings(walls, wall_px, cfg), wall_px)


def close_openings(walls: np.ndarray, wall_px: int, cfg: dict) -> np.ndarray:
    """Join collinear wall segments across gaps up to max_gap (doors, windows, aligned openings).
    A wall that stops short of a perpendicular wall is not extended: tried, it also extended
    furniture drawn against walls and cut rooms apart."""
    o = cfg["openings"]
    seg, gap = int(round(o["min_segment"] * wall_px)), int(round(o["max_gap"] * wall_px))
    m = walls.astype(np.uint8)
    horizontal = cv2.morphologyEx(m, cv2.MORPH_OPEN, _rect(seg, 1))
    vertical = cv2.morphologyEx(m, cv2.MORPH_OPEN, _rect(1, seg))
    joined = cv2.morphologyEx(horizontal, cv2.MORPH_CLOSE, _rect(gap, 1)) | cv2.morphologyEx(vertical, cv2.MORPH_CLOSE, _rect(1, gap))
    return (m | joined) > 0
