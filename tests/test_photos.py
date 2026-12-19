from PIL import Image, ImageEnhance, ImageFilter
import io

import pytest

from drawings import room, save
from image_evidence.photos import DEFAULT_PHOTO_SETTINGS, check_photo_file, find_duplicates, photo_settings, prepare_image


def codes(issues):
    return [i["code"] for i in issues]


def test_a_good_photo_is_usable_with_its_measurements(tmp_path):
    result = check_photo_file(save(room(), tmp_path / "room.jpg"))
    assert result.usable and result.warnings == []
    assert (result.width, result.height) == (3000, 2000)
    assert result.exif == {"taken_at": "2026-11-13T15:48:50", "orientation": 1, "camera": None, "has_gps": False}
    assert len(result.sha256) == 64 and len(result.dhash) == 16
    assert set(result.metrics) == {"mean_brightness", "dark_share", "bright_share", "sharpness"}


def test_exif_orientation_turns_the_photo_upright(tmp_path):
    result = check_photo_file(save(room(), tmp_path / "portrait.jpg", orientation=6))  # phone held upright
    assert (result.width, result.height) == (2000, 3000) and result.exif["orientation"] == 6


@pytest.mark.parametrize("make,code", [
    (lambda im: ImageEnhance.Brightness(im).enhance(0.15), "too_dark"),
    (lambda im: ImageEnhance.Brightness(im).enhance(3.0), "too_bright"),
    (lambda im: im.filter(ImageFilter.GaussianBlur(8)), "blurry"),
    (lambda im: im.resize((600, 400)), "too_small"),
])
def test_each_reject_reason_with_a_message_a_person_can_act_on(tmp_path, make, code):
    result = check_photo_file(save(make(room()), tmp_path / f"{code}.jpg"))
    assert code in codes(result.rejections) and not result.usable
    assert all(len(r["message"]) > 30 for r in result.rejections)


def test_a_file_that_is_not_an_image_is_rejected(tmp_path):
    path = tmp_path / "photo.jpg"
    path.write_text("not an image")
    assert codes(check_photo_file(path).rejections) == ["unreadable"]


def test_missing_capture_time_is_only_a_warning(tmp_path):
    result = check_photo_file(save(room(), tmp_path / "sent-by-chat.jpg", taken=None))
    assert result.usable and codes(result.warnings) == ["no_capture_time"]


def test_a_capture_time_in_the_future_is_a_warning(tmp_path):
    result = check_photo_file(save(room(), tmp_path / "clock.jpg", taken="2999:01:01 00:00:00"))
    assert result.usable and codes(result.warnings) == ["capture_time_in_future"]


def test_gps_is_reported_present_but_never_read(tmp_path):
    result = check_photo_file(save(room(), tmp_path / "gps.jpg", gps=True))
    assert result.exif["has_gps"] is True
    assert set(result.exif) == {"taken_at", "orientation", "camera", "has_gps"}


def test_near_duplicates_point_to_the_first_photo(tmp_path):
    base = room()
    original = check_photo_file(save(base, tmp_path / "a.jpg"))
    shifted = check_photo_file(save(base.crop((60, 40, 3000, 2000)).resize((3000, 2000)), tmp_path / "b.jpg"))
    other = check_photo_file(save(room(seed=7), tmp_path / "c.jpg"))
    assert find_duplicates([original, shifted, other]) == {shifted.path: original.path}
    strict = photo_settings({"duplicates": {"max_hash_distance": 0}})
    assert find_duplicates([original, shifted, other], strict) == {}


def test_settings_override_the_defaults_section_by_section(tmp_path):
    settings = photo_settings({"size": {"min_short_side_px": 2500}})
    assert settings["size"]["min_short_side_px"] == 2500
    assert settings["exposure"] == DEFAULT_PHOTO_SETTINGS["exposure"]
    assert DEFAULT_PHOTO_SETTINGS["size"]["min_short_side_px"] == 720  # the defaults are not changed
    result = check_photo_file(save(room(), tmp_path / "room.jpg"), settings)
    assert codes(result.rejections) == ["too_small"]


def test_prepare_image_is_upright_resized_and_without_exif(tmp_path):
    path = save(room(), tmp_path / "portrait.jpg", orientation=6, gps=True)
    data = prepare_image(path, max_px=1000, quality=85)
    with Image.open(io.BytesIO(data)) as image:
        assert image.format == "JPEG"
        assert image.size == (667, 1000)  # upright: the long side is the height
        assert len(image.getexif()) == 0 and "exif" not in image.info
