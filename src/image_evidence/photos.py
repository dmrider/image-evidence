"""Photo checks: is a photo usable, measured by code alone (no model call).

Each photo is decoded once, turned upright by its EXIF orientation, and measured:
- size: the short side in pixels;
- exposure: mean brightness and the share of near-black and near-white pixels;
- sharpness: variance of the Laplacian in each tile of a grid over a grayscale copy scaled to a fixed
  width (so the score does not depend on the camera), taking a high percentile of the tiles: a blurred
  photo is soft everywhere, while a sharp photo of a plain wall still has some crisp edges;
- a 64-bit difference hash (dHash) for near-duplicates: two photos whose hashes differ in only a few
  bits show the same view;
- EXIF: capture time, orientation, camera, and whether GPS is present (the coordinates are never read
  out: they can be a home address).

`check_photo_file` gives one photo's measurements, rejections and warnings; `find_duplicates` compares
the photos of one submission. The thresholds are settings (`DEFAULT_PHOTO_SETTINGS`, same shape);
`prepare_image` re-encodes a photo without EXIF before it leaves the machine.
"""

import copy
import hashlib
import io
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

EXIF_ORIENTATION, EXIF_MODEL, EXIF_IFD, GPS_IFD = 0x0112, 0x0110, 0x8769, 0x8825
EXIF_DATETIME_ORIGINAL = 0x9003

# The thresholds, calibrated on 18 phone photos of rooms (least sharp real photo 62; a Gaussian blur of
# sigma 4 at 4000 px scores 16; different views at least 19 bits apart, a copy shifted by 2-3% 6 bits).
DEFAULT_PHOTO_SETTINGS: dict = {
    # Reject a photo whose short side has fewer pixels: a thumbnail or a screenshot of a photo.
    "size": {"min_short_side_px": 720},
    # Brightness 0-255 of the upright grayscale photo.
    "exposure": {
        "dark_level": 20,  # a pixel at or below this is near-black
        "bright_level": 245,  # a pixel at or above this is near-white
        "min_mean_brightness": 45,
        "max_dark_share": 0.6,
        "max_mean_brightness": 225,
        "max_bright_share": 0.5,
    },
    # Laplacian variance per tile of a grid x grid split of a copy scaled to measure_width_px, then this
    # percentile of the tiles.
    "sharpness": {
        "measure_width_px": 1600,
        "grid": 4,
        "tile_percentile": 90,
        "min_sharpness": 30,  # below: rejected as blurry
        "warn_sharpness": 50,  # below: a warning
    },
    # Two photos whose 64-bit difference hashes differ in at most this many bits show the same view.
    "duplicates": {"max_hash_distance": 10},
}


def photo_settings(overrides: dict | None = None) -> dict:
    """`DEFAULT_PHOTO_SETTINGS` with `overrides` on top, section by section."""
    merged = copy.deepcopy(DEFAULT_PHOTO_SETTINGS)
    for section, values in (overrides or {}).items():
        merged.setdefault(section, {}).update(values)
    return merged


@dataclass
class PhotoChecks:
    path: str
    sha256: str
    width: int | None = None  # upright, after the EXIF orientation
    height: int | None = None
    metrics: dict = field(default_factory=dict)  # mean_brightness, dark_share, bright_share, sharpness
    dhash: str | None = None  # 16 hex digits
    exif: dict = field(default_factory=dict)  # taken_at, orientation, camera, has_gps
    rejections: list[dict] = field(default_factory=list)  # {code, message}: the photo is not usable
    warnings: list[dict] = field(default_factory=list)  # usable, but worth a look

    @property
    def usable(self) -> bool:
        return not self.rejections


def _issue(code: str, message: str) -> dict:
    return {"code": code, "message": message}


def _exif(image: Image.Image) -> dict:
    exif = image.getexif()
    taken = exif.get_ifd(EXIF_IFD).get(EXIF_DATETIME_ORIGINAL)
    try:
        taken_at = datetime.strptime(str(taken).strip(), "%Y:%m:%d %H:%M:%S").isoformat() if taken else None
    except ValueError:
        taken_at = None
    return {
        "taken_at": taken_at,
        "orientation": exif.get(EXIF_ORIENTATION, 1),
        "camera": str(exif.get(EXIF_MODEL)).strip() if exif.get(EXIF_MODEL) else None,
        "has_gps": bool(exif.get_ifd(GPS_IFD)),
    }


def _gray(image: Image.Image, width: int) -> np.ndarray:
    gray = image.convert("L")
    height = max(1, round(gray.height * width / gray.width))
    return np.asarray(gray.resize((width, height), Image.Resampling.BILINEAR), dtype=np.float64)


def _laplacian_variance(gray: np.ndarray) -> float:
    lap = gray[1:-1, :-2] + gray[1:-1, 2:] + gray[:-2, 1:-1] + gray[2:, 1:-1] - 4 * gray[1:-1, 1:-1]
    return float(lap.var())


def sharpness(gray: np.ndarray, grid: int, percentile: float) -> float:
    """The `percentile` of the Laplacian variance over a grid x grid split of the photo: low when it is soft everywhere."""
    h, w = gray.shape
    tiles = [_laplacian_variance(gray[i * h // grid:(i + 1) * h // grid, j * w // grid:(j + 1) * w // grid])
             for i in range(grid) for j in range(grid)]
    return float(np.percentile(tiles, percentile))


def dhash(image: Image.Image) -> str:
    """64-bit difference hash: is each pixel of a 9 x 8 grayscale thumbnail brighter than its right neighbour."""
    small = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return f"{int(''.join('1' if b else '0' for b in bits), 2):016x}"


def hash_distance(a: str, b: str) -> int:
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def check_photo_file(path: str | Path, settings: dict | None = None) -> PhotoChecks:
    """One photo's measurements, rejections and warnings. `settings` has the shape of
    `DEFAULT_PHOTO_SETTINGS` (its `size`, `exposure` and `sharpness`); default: those."""
    settings = settings or DEFAULT_PHOTO_SETTINGS
    path = Path(path)
    data = path.read_bytes()
    result = PhotoChecks(str(path), hashlib.sha256(data).hexdigest())
    try:
        with Image.open(path) as raw:
            raw.load()
            result.exif = _exif(raw)
            image = ImageOps.exif_transpose(raw).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        result.rejections.append(_issue("unreadable", f"The file could not be read as an image ({exc.__class__.__name__})."))
        return result

    result.width, result.height = image.size
    size, exposure, blur = settings["size"], settings["exposure"], settings["sharpness"]

    gray_full = np.asarray(image.convert("L"), dtype=np.uint8)
    mean = float(gray_full.mean())
    dark = float((gray_full <= exposure["dark_level"]).mean())
    bright = float((gray_full >= exposure["bright_level"]).mean())
    sharp = sharpness(_gray(image, blur["measure_width_px"]), blur["grid"], blur["tile_percentile"])
    result.metrics = {"mean_brightness": round(mean, 1), "dark_share": round(dark, 3),
                      "bright_share": round(bright, 3), "sharpness": round(sharp, 1)}
    result.dhash = dhash(image)

    short = min(image.size)
    if short < size["min_short_side_px"]:
        result.rejections.append(_issue("too_small", f"The photo is {image.width} x {image.height} pixels; it needs at "
                                                     f"least {size['min_short_side_px']} on its short side. "
                                                     "Send the original photo, not a thumbnail or a screenshot."))
    if mean < exposure["min_mean_brightness"] or dark > exposure["max_dark_share"]:
        result.rejections.append(_issue("too_dark", "The photo is too dark to see the room. Turn on the lights or "
                                                    "open the blinds and take it again."))
    elif mean > exposure["max_mean_brightness"] or bright > exposure["max_bright_share"]:
        result.rejections.append(_issue("too_bright", "The photo is washed out. Avoid pointing the camera at a "
                                                      "window or a lamp and take it again."))
    exposed = not any(r["code"] in ("too_dark", "too_bright", "too_small") for r in result.rejections)
    # A dark photo has little contrast and also scores as blurry; the light is what to fix. A thumbnail
    # is too small to judge sharpness.
    if exposed and sharp < blur["min_sharpness"]:
        result.rejections.append(_issue("blurry", "The photo is blurry. Hold the phone still, let it focus and take "
                                                  "it again."))
    elif exposed and sharp < blur["warn_sharpness"]:
        result.warnings.append(_issue("soft", "The photo is a little soft; details may be hard to see."))

    if result.exif["taken_at"] is None:
        result.warnings.append(_issue("no_capture_time", "The photo has no capture time (EXIF). It may have been "
                                                         "edited or sent through a messaging app."))
    elif datetime.fromisoformat(result.exif["taken_at"]) > datetime.now():
        result.warnings.append(_issue("capture_time_in_future", "The photo's capture time is in the future; the "
                                                                "camera clock may be wrong."))
    return result


def find_duplicates(photos: list[PhotoChecks], settings: dict | None = None) -> dict[str, str]:
    """Photo path -> the earlier photo it repeats, for photos whose hash is within the duplicate distance.

    The first photo of a group is kept; each later one points to it. Identical files always match.
    """
    max_distance = (settings or DEFAULT_PHOTO_SETTINGS)["duplicates"]["max_hash_distance"]
    repeats: dict[str, str] = {}
    kept: list[PhotoChecks] = []
    for photo in photos:
        if photo.dhash is None:
            continue
        original = next((k for k in kept if k.sha256 == photo.sha256
                         or hash_distance(k.dhash, photo.dhash) <= max_distance), None)
        if original is None:
            kept.append(photo)
        else:
            repeats[photo.path] = original.path
    return repeats


def prepare_image(path: str | Path, max_px: int, quality: int) -> bytes:
    """The photo upright, at most `max_px` on its long side, as JPEG without EXIF, so no GPS, camera or
    capture time leaves the machine with it."""
    with Image.open(path) as raw:
        image = ImageOps.exif_transpose(raw).convert("RGB")
    image.thumbnail((max_px, max_px), Image.Resampling.LANCZOS)
    out = io.BytesIO()
    image.save(out, format="JPEG", quality=quality)  # no exif= argument: nothing is copied over
    return out.getvalue()
