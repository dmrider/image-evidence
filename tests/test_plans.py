"""Walls and areas on the made-up plan of tests/drawings.py."""

import numpy as np
import pytest

from drawings import ROOMS, WALL, centre, plan
from image_evidence.plans.areas import Seed, grow_areas
from image_evidence.plans.walls import DEFAULT_PLAN_SETTINGS, find_walls, settings

NAMED = [k for k in ROOMS if k != "closet"]


@pytest.fixture(scope="module")
def walls():
    return find_walls(plan())


@pytest.fixture(scope="module")
def result(walls):
    return grow_areas(walls, [Seed(k, *centre(k), "label") for k in NAMED])


def box(area):
    xs, ys = zip(*area.outline)
    return min(xs), min(ys), max(xs), max(ys)


def test_wall_thickness_is_measured(walls):
    assert walls.wall_px == WALL


def test_single_strokes_are_not_walls(walls):
    assert not walls.walls[60, 300]          # the dimension line
    assert walls.dark[60, 300]


def test_door_gaps_are_closed(walls):
    assert not walls.walls[225, 450] and walls.closed[225, 450]   # the door between west top and east


def test_every_name_gets_its_own_area_with_its_walls_as_outline(result):
    named = {a.key: a for a in result.areas if a.source == "label"}
    assert sorted(named) == sorted(NAMED)
    for key, area in named.items():
        assert area.labels == [key]
        assert all(abs(got - want) <= 2 for got, want in zip(box(area), ROOMS[key])), key


def test_an_enclosed_space_with_no_seed_becomes_an_area(result):
    spaces = [a for a in result.areas if a.source == "space"]
    assert len(spaces) == 1
    assert all(abs(got - want) <= 2 for got, want in zip(box(spaces[0]), ROOMS["closet"]))


def test_the_setback_around_the_building_is_left_out(result):
    assert all(box(a)[0] >= 100 for a in result.areas)


def test_two_seeds_on_one_point_give_one_area_with_a_warning(walls):
    x, y = centre("west_top")
    res = grow_areas(walls, [Seed("a", x, y, "label"), Seed("b", x, y, "label")])
    area = next(a for a in res.areas if a.key == "a")
    assert area.labels == ["a", "b"] and area.warnings == ["several_labels"]
    assert [w["code"] for w in res.warnings] == ["several_labels"]


def test_a_tap_adds_an_area(walls, result):
    seeds = [Seed(k, *centre(k), "label") for k in NAMED] + [Seed("tap:1", *centre("closet"), "tap")]
    tapped = grow_areas(walls, seeds)
    area = next(a for a in tapped.areas if "tap:1" in a.labels)
    assert area.source == "tap"
    assert all(abs(got - want) <= 2 for got, want in zip(box(area), ROOMS["closet"]))


def test_a_seed_on_a_wall_finds_its_room(walls):
    res = grow_areas(walls, [Seed("X", 445, 300, "label")])    # on the strokes between west top and east
    assert any("X" in a.labels and a.area_px > 1000 for a in res.areas)


def test_a_seed_outside_every_space_is_a_warning(walls):
    res = grow_areas(walls, [Seed("nowhere", 20, 20, "label")])
    assert any(w["code"] == "seed_outside" for w in res.warnings)
    assert np.isfinite(res.outside_px)


def test_settings_are_a_copy_and_sizes_scale_with_the_wall(walls):
    cfg = settings()
    cfg["openings"]["max_gap"] = 1.0
    assert DEFAULT_PLAN_SETTINGS["openings"]["max_gap"] == 9.5
    narrow = find_walls(plan(), cfg)
    assert not narrow.closed[225, 450]                          # a 50 px door stays open at 14 px
