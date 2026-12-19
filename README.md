# image-evidence

Read property photos and floor plan pictures as evidence, with code alone (no model call).

- **Photo checks**: is a photo usable? Size, exposure (too dark, washed out), sharpness (blurry,
  soft), near-duplicates by a difference hash, and EXIF: capture time, orientation, camera, and
  whether GPS is present (never the coordinates). Each rejection carries a message a person can
  act on. The thresholds are settings.
- **An EXIF-free re-encode**: a photo upright, resized, as JPEG without EXIF, so no GPS position
  leaves the machine when you send it on (to a model, say).
- **Walls of a floor plan picture**: where two dark strokes run parallel at a wall's thickness
  apart, or the line work is solid; the wall thickness is measured on each picture and every other
  size is a multiple of it. Door and window gaps are closed.
- **Room areas**: grown from seeds (where a room's name is printed, or a user's tap) by levels of
  clearance, so two seeds in one open space meet at its narrowest point. Enclosed spaces with no
  seed become areas; the setback around the building is left out.
- **Corrections**: add an area with a tap (clipped against the other areas), check a drawn
  outline, merge two touching areas.

Status: `0.x`. The API may change between minor versions until 1.0. The plan reader has been
tuned on few plans (walls drawn as two thin strokes); check the settings on your own plans.

## Install

Releases are wheels attached to the GitHub Releases of this repo (not on PyPI):

```sh
pip install https://github.com/dmrider/image-evidence/releases/download/v0.0.1/image_evidence-0.0.1-py3-none-any.whl
```

## Example

```python
from image_evidence.photos import check_photo_file, find_duplicates, photo_settings, prepare_image

settings = photo_settings({"size": {"min_short_side_px": 1000}})
checks = [check_photo_file(p, settings) for p in ["kitchen-1.jpg", "kitchen-2.jpg"]]
for c in checks:
    print(c.path, c.usable, [r["message"] for r in c.rejections], c.metrics)
print(find_duplicates(checks, settings))          # {later photo: the earlier one it repeats}
jpeg = prepare_image("kitchen-1.jpg", max_px=1568, quality=85)   # no EXIF in these bytes
```

```python
import cv2
from image_evidence.plans.areas import Seed, grow_areas
from image_evidence.plans.outlines import tap_area
from image_evidence.plans.walls import find_walls

gray = cv2.cvtColor(cv2.imread("plan.png"), cv2.COLOR_BGR2GRAY)
walls = find_walls(gray)                           # walls.wall_px: the measured thickness
result = grow_areas(walls, [Seed("Kitchen", 316, 750, "label"), Seed("Hall", 611, 585, "label")])
for area in result.areas:
    print(area.key or "(unnamed)", area.source, area.area_px, area.outline[:3])
```

Settings have the shape of `DEFAULT_PHOTO_SETTINGS` (`image_evidence/photos.py`) and
`DEFAULT_PLAN_SETTINGS` (`image_evidence/plans/walls.py`), with comments on each value. Plan
outlines are in the picture's pixels.

## Development

```sh
pip install -e ".[dev]"
pytest
python -I scripts/license_check.py   # in an environment with only the default install
```

The test photos and plans are made up and drawn by `tests/drawings.py`.

## Licence

Apache-2.0: see `LICENSE` and `NOTICE`. Third-party licences: `THIRD_PARTY_NOTICES.md`.
