"""Made-up photos and plans, drawn in code: the tests use no real photo or plan."""

import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from image_evidence.photos import EXIF_DATETIME_ORIGINAL, EXIF_IFD, EXIF_ORIENTATION

GPS_IFD = 0x8825


def room(width=3000, height=2000, seed=1) -> Image.Image:
    """A made-up room: wall, floor, a window, furniture blocks and floorboards, with crisp edges."""
    rng = random.Random(seed)
    image = Image.new("RGB", (width, height), (180, 175, 170))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, int(height * 0.65), width, height), fill=(110, 80, 60))  # floor
    draw.rectangle((int(width * 0.55), int(height * 0.15), int(width * 0.8), int(height * 0.5)),
                   fill=(210, 225, 240), outline=(40, 40, 40), width=12)
    for _ in range(25):
        x, y = rng.randrange(width - 300), rng.randrange(int(height * 0.4), height - 200)
        draw.rectangle((x, y, x + rng.randrange(80, 300), y + rng.randrange(60, 200)),
                       fill=tuple(rng.randrange(30, 220) for _ in range(3)))
    for x in range(0, width, 40):  # floorboards
        draw.line((x, int(height * 0.65), x, height), fill=(80, 60, 45), width=3)
    return image


def save(image: Image.Image, path: Path, taken="2026:11:13 15:48:50", orientation=1, gps=False) -> Path:
    exif = Image.Exif()
    exif[EXIF_ORIENTATION] = orientation
    if taken:
        exif.get_ifd(EXIF_IFD)[EXIF_DATETIME_ORIGINAL] = taken
    if gps:
        exif.get_ifd(GPS_IFD)[1] = "N"  # GPSLatitudeRef: enough to mark GPS as present
    image.save(path, quality=90, exif=exif)
    return path


# A made-up plan, 900 x 700 px: a building from (100, 100) to (800, 600) with walls drawn as two
# 2-px strokes 14 px apart, three rooms and a closet, doors as gaps, a white setback around it, and
# single-stroke clutter (a dimension line, text-like marks) that must not read as walls.
WALL = 14
# Inner faces of each space: (x0, y0, x1, y1).
ROOMS = {
    "west_top": (116, 116, 441, 341),
    "west_bottom": (116, 359, 441, 584),
    "east": (459, 116, 784, 584),
    "closet": (659, 116, 784, 241),
}


def _strokes(gray: np.ndarray, x0: int, y0: int, x1: int, y1: int, gaps=()) -> None:
    """A wall along a horizontal or vertical centre line, as two strokes WALL px apart, with door gaps."""
    horizontal = y0 == y1
    lo, hi = (x0, x1) if horizontal else (y0, y1)
    cuts = sorted(gaps)
    spans, start = [], lo
    for a, b in cuts:
        spans.append((start, a))
        start = b
    spans.append((start, hi))
    for a, b in spans:
        for offset in (-WALL // 2, WALL // 2):
            if horizontal:
                cv2.line(gray, (a, y0 + offset), (b, y0 + offset), 0, 2)
            else:
                cv2.line(gray, (x0 + offset, a), (x0 + offset, b), 0, 2)


def plan() -> np.ndarray:
    """The made-up plan as a grayscale picture (uint8)."""
    gray = np.full((700, 900), 255, np.uint8)
    # Outer walls (centre lines 7 px inside the building's edge), the front door at the bottom.
    _strokes(gray, 101, 107, 799, 107)
    _strokes(gray, 101, 593, 799, 593, gaps=[(600, 660)])
    _strokes(gray, 107, 101, 107, 599)
    _strokes(gray, 793, 101, 793, 599)
    # Inner walls: west rooms / east room, with a door; west top / west bottom, with a door.
    _strokes(gray, 450, 114, 450, 586, gaps=[(200, 250)])
    _strokes(gray, 114, 350, 443, 350, gaps=[(250, 300)])
    # The closet in the east room's top right corner, its door on the left.
    _strokes(gray, 650, 114, 650, 250, gaps=[(160, 200)])
    _strokes(gray, 657, 250, 786, 250)
    # Clutter: a dimension line above the building and text-like marks inside the rooms.
    cv2.line(gray, (100, 60), (800, 60), 0, 1)
    for x in (100, 800):
        cv2.line(gray, (x, 52), (x, 68), 0, 1)
    for x, y in ((240, 220), (240, 470), (560, 400)):
        cv2.putText(gray, "ROOM", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 0, 1, cv2.LINE_AA)
    return gray


def centre(name: str) -> tuple[float, float]:
    x0, y0, x1, y1 = ROOMS[name]
    return (x0 + x1) / 2, (y0 + y1) / 2
