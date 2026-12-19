"""Corrections to the areas of a plan: add an area with a tap, check a drawn or moved outline, merge.

Code decides every outline:

- **Tap.** The areas grow again from every existing area's seed plus the tap, over the plan's walls.
  The new area is then clipped: it never covers another area except the one it was tapped in, which
  gives up that part. A tap on a wall, outside the building or in a space too small gives no area,
  with a reason ("draw it").
- **Drawn or moved outline.** A user polygon is accepted when it has at least three corners, lies
  inside the image, has an area, and its edges do not cross; it is kept as drawn.
- **Merge.** Two outlines become their union; they must touch or overlap (within a tolerance, such
  as a wall's thickness), so a merge never gives two pieces.

`clip_new_area` is the clipping step alone, for an area found another way (say, from a PDF's vector
walls). Outlines are lists of [x, y] in the picture's pixels.
"""

from dataclasses import dataclass

from shapely.geometry import Point, Polygon
from shapely.ops import unary_union
from shapely.validation import explain_validity

from image_evidence.plans.areas import Seed, grow_areas
from image_evidence.plans.walls import DEFAULT_PLAN_SETTINGS, Walls

class OutlineError(ValueError):
    """The outline cannot be used; the message says what to do."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message

    def issue(self) -> dict:
        return {"code": self.code, "message": self.message}


@dataclass
class ExistingArea:
    id: str
    name: str
    seed: tuple[float, float] | None
    outline: list[list[float]] | None


def to_polygon(outline) -> Polygon | None:
    """A shapely polygon for an outline (repaired when invalid), or None with fewer than three corners."""
    if not outline or len(outline) < 3:
        return None
    poly = Polygon(outline)
    return poly if poly.is_valid else poly.buffer(0)


def to_coords(poly) -> list[list[float]]:
    """A polygon's corners as [x, y] lists, rounded to 0.1 px; of a multi-polygon, its largest part."""
    if poly.geom_type != "Polygon":
        poly = max(poly.geoms, key=lambda g: g.area)
    return [[round(x, 1), round(y, 1)] for x, y in poly.exterior.coords[:-1]]


def check_outline(outline: list[list[float]], width: int, height: int) -> list[list[float]]:
    """A user's polygon, checked; raises OutlineError with a reason."""
    if not outline or len(outline) < 3:
        raise OutlineError("too_few_corners", "An outline needs at least three corners.")
    if any(not (0 <= x <= width and 0 <= y <= height) for x, y in outline):
        raise OutlineError("outside_image", f"Every corner must be inside the plan image ({width} x {height} px).")
    poly = Polygon(outline)
    if not poly.is_valid and "Self-intersection" in explain_validity(poly):
        raise OutlineError("self_crossing", "The outline's edges cross. Move the corners so the edges only meet at "
                                            "the corners.")
    if poly.area < 1 or not poly.is_valid:
        raise OutlineError("no_area", "The outline has no area: its corners are on one line or repeat.")
    return [[round(float(x), 1), round(float(y), 1)] for x, y in outline]


def merge_outlines(a: list[list[float]], b: list[list[float]], tolerance: float) -> list[list[float]]:
    """The union of two touching outlines; raises OutlineError when they are apart."""
    pa, pb = to_polygon(a), to_polygon(b)
    if pa is None or pb is None:
        raise OutlineError("no_outline", "Both areas need an outline to be merged. Draw the missing one first.")
    if pa.distance(pb) > tolerance:
        raise OutlineError("not_touching", "The two areas do not touch, so they cannot be merged into one.")
    union = unary_union([pa.buffer(tolerance / 2), pb.buffer(tolerance / 2)]).buffer(-tolerance / 2)
    return to_coords(union.simplify(0.5))


def tap_area(
    walls: Walls, areas: list[ExistingArea], x: float, y: float, cfg: dict | None = None
) -> tuple[list[list[float]], dict]:
    """The outline of a new area at the tap (x, y) on a plan with these `walls`, and how the existing
    areas change. Finding the walls is the slow part: keep them for the next tap.

    Returns (outline, changed): `changed` maps an area ID to its new outline, for the area the tap fell in, which
    gives up the new area's part. Raises OutlineError when no area can be grown there."""
    cfg = cfg or DEFAULT_PLAN_SETTINGS
    seeds = [Seed(a.id, a.seed[0], a.seed[1], "label") for a in areas if a.seed]
    seeds.append(Seed("__tap__", x, y, "tap"))
    result = grow_areas(walls, seeds, cfg)
    grown = next((a for a in result.areas if a.key == "__tap__" or "__tap__" in a.labels), None)
    if grown is None or not grown.outline:
        raise OutlineError("no_space_at_tap", "No room could be found at that point: it is on a wall, outside the "
                                              "building, or in a space the walls do not close. Draw the area instead.")
    if grown.key != "__tap__":
        holder = next((a.name for a in areas if a.id == grown.key), "another area")
        raise OutlineError("seed_taken", f"That point belongs to {holder}, whose middle is the same spot. Tap nearer "
                                         "the middle of the missing room, or draw it.")
    return clip_new_area(to_polygon(grown.outline), areas, x, y, cfg["spaces"]["min_area"] * walls.wall_px ** 2)


def clip_new_area(new: Polygon, areas: list[ExistingArea], x: float, y: float, min_area: float) -> tuple[list, dict]:
    """The new area without the other areas, inside the area it was tapped in (which gives up that part).

    Returns (outline, changed) as `tap_area`; raises OutlineError when less than `min_area` is left."""
    tap = Point(x, y)
    container = next((a for a in areas if (p := to_polygon(a.outline)) is not None and p.contains(tap)), None)
    others = [to_polygon(a.outline) for a in areas if a is not container and a.outline]
    others = [p for p in others if p is not None]
    if others:
        new = new.difference(unary_union(others))
    if container is not None:
        new = new.intersection(to_polygon(container.outline))
    if new.is_empty or new.area < min_area:
        raise OutlineError("no_space_at_tap", "No room could be found at that point that is not already an area. "
                                              "Draw the area instead.")
    if new.geom_type != "Polygon":   # keep the piece under the tap, else the largest
        pieces = list(new.geoms)
        new = next((g for g in pieces if g.contains(tap)), max(pieces, key=lambda g: g.area))
    changed = {}
    if container is not None:
        rest = to_polygon(container.outline).difference(new)
        if rest.is_empty or rest.area < min_area:
            raise OutlineError("already_an_area", f"That point is already inside {container.name}, and a new area there "
                                                  "would take all of it. Rename that area, or draw the new one.")
        changed[container.id] = to_coords(rest)
    return to_coords(new), changed
