"""Corrections: tap, drawn outlines and merges, on the made-up plan."""

import pytest
from shapely.geometry import box as rect

from drawings import ROOMS, centre, plan
from image_evidence.plans.outlines import (
    ExistingArea,
    OutlineError,
    check_outline,
    clip_new_area,
    merge_outlines,
    tap_area,
    to_coords,
    to_polygon,
)
from image_evidence.plans.walls import find_walls


def square(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


@pytest.fixture(scope="module")
def walls():
    return find_walls(plan())


def existing(names, east_covers_closet=False):
    """Areas as a first reading left them. The east room's outline leaves the closet out, unless
    `east_covers_closet` (the walls were misread and the closet went into the east room)."""
    areas = []
    for name in names:
        if name == "east" and not east_covers_closet:
            outline = to_coords(rect(*ROOMS["east"]).difference(rect(*ROOMS["closet"])))
        else:
            outline = square(*ROOMS[name])
        areas.append(ExistingArea(name, name.replace("_", " "), centre(name), outline))
    return areas


def code(call):
    with pytest.raises(OutlineError) as caught:
        call()
    return caught.value.code


def test_check_outline_accepts_a_polygon_and_rounds_it():
    assert check_outline([[1.04, 2], [10, 2], [10, 9.96]], 100, 100) == [[1.0, 2.0], [10.0, 2.0], [10.0, 10.0]]


@pytest.mark.parametrize("outline,expected", [
    ([[0, 0], [10, 0]], "too_few_corners"),
    ([[0, 0], [10, 0], [10, 200]], "outside_image"),
    ([[0, 0], [10, 10], [10, 0], [0, 10]], "self_crossing"),
    ([[0, 0], [0.5, 0], [0.5, 0.5]], "no_area"),   # less than 1 px of area
])
def test_check_outline_says_what_is_wrong(outline, expected):
    error = None
    try:
        check_outline(outline, 100, 100)
    except OutlineError as exc:
        error = exc
    assert error.code == expected and len(error.message) > 20
    assert error.issue() == {"code": expected, "message": error.message}


def test_merge_joins_two_rooms_across_their_wall():
    merged = to_polygon(merge_outlines(square(*ROOMS["west_top"]), square(*ROOMS["west_bottom"]), 20))
    assert merged.geom_type == "Polygon"
    assert merged.area > rect(*ROOMS["west_top"]).area + rect(*ROOMS["west_bottom"]).area


def test_rooms_apart_cannot_be_merged():
    assert code(lambda: merge_outlines(square(*ROOMS["west_top"]), square(*ROOMS["closet"]), 14)) == "not_touching"
    assert code(lambda: merge_outlines(square(*ROOMS["west_top"]), None, 14)) == "no_outline"


def test_a_tap_brings_back_a_missing_room(walls):
    outline, changed = tap_area(walls, existing(["west_top", "west_bottom", "east"]), *centre("closet"))
    xs, ys = zip(*outline)
    assert all(abs(g - w) <= 2 for g, w in zip((min(xs), min(ys), max(xs), max(ys)), ROOMS["closet"]))
    assert changed == {}


def test_a_tap_inside_an_area_splits_it(walls):
    areas = existing(["west_top", "west_bottom", "east"], east_covers_closet=True)
    outline, changed = tap_area(walls, areas, *centre("closet"))
    assert list(changed) == ["east"]
    rest = to_polygon(changed["east"])
    assert rest.area == pytest.approx(rect(*ROOMS["east"]).area - to_polygon(outline).area, rel=0.01)


def test_a_tap_where_no_room_is_found_says_why(walls):
    assert code(lambda: tap_area(walls, existing(["east"]), 20, 20)) == "no_space_at_tap"
    taken = existing(["west_top", "west_bottom", "east", "closet"])
    assert code(lambda: tap_area(walls, taken, *centre("west_top"))) == "seed_taken"


def test_clip_new_area_keeps_the_part_under_the_tap():
    areas = [ExistingArea("a", "A", None, square(0, 0, 50, 100))]
    outline, changed = clip_new_area(rect(25, 0, 100, 100), areas, 75, 50, min_area=10)
    assert to_polygon(outline).bounds == (50.0, 0.0, 100.0, 100.0) and changed == {}
    assert code(lambda: clip_new_area(rect(0, 0, 50, 100), areas, 25, 50, min_area=10)) == "already_an_area"


def test_to_coords_takes_the_largest_part():
    two = rect(0, 0, 10, 10).union(rect(20, 0, 50, 10))
    assert to_polygon(to_coords(two)).area == pytest.approx(300)
