from io import BytesIO
from random import Random
from unittest.mock import Mock

import pytest
from PIL import Image, ImageChops

from ai_camera_roll.images import ImageResponseError
from ai_camera_roll.repair import (
    RepairRegion, composite_candidate, encode_png, estimate_candidate_offset, measure_change, repair_photo,
)


class SolidEdit:
    def __init__(self, size=(100, 100)):
        self.size = size
        self.inputs = None

    def generate(self, prompt, *, references):
        self.inputs = references
        return encode_png(Image.new("RGB", self.size, (10, 110, 180)))


def test_repair_preserves_every_pixel_outside_box():
    source = Image.new("RGB", (317, 257), (100, 100, 100))
    region = RepairRegion((5, 70, 95, 142), feather=8)
    model = SolidEdit()
    result = repair_photo(source, region=region, prompt="Add a blue mug.",
                          image_model=model, references=(b"canonical",))
    assert result.image.size == source.size
    assert Image.open(BytesIO(model.inputs[0])).size == (256, 256)
    assert model.inputs[1] == b"canonical"
    assert result.context_box == (0, 0, 256, 256)
    assert result.image.getpixel((7, 72)) != (10, 110, 180)
    assert result.image.getpixel((30, 100)) == (10, 110, 180)
    assert source.getpixel((30, 100)) == (100, 100, 100)
    assert measure_change(source, result.image, region) == {
        "inside_changed": 90 * 72, "outside_changed": 0,
        "outside_pixels": 317 * 257 - 90 * 72,
        "outside_changed_by_at_least_24": 0,
    }


def test_wide_box_replays_full_patch_without_moving_coordinates():
    source = Image.new("RGB", (200, 100), "red")
    region = RepairRegion((10, 0, 190, 100), feather=0)
    result = composite_candidate(source, candidate=Image.new("RGB", (180, 180), "blue"), region=region)
    assert result.getpixel((10, 0)) == (0, 0, 255)
    assert result.getpixel((189, 99)) == (0, 0, 255)
    assert result.getpixel((190, 99)) == (255, 0, 0)


def test_outside_change_counts_light_and_strong_pixel_differences():
    source = Image.new("RGB", (10, 10))
    edited = source.copy()
    edited.putpixel((1, 1), (3, 0, 0))
    edited.putpixel((0, 0), (24, 0, 0))
    edited.putpixel((7, 7), (0, 1, 0))
    metrics = measure_change(source, edited, RepairRegion((1, 1, 3, 3), feather=0))
    assert metrics["inside_changed"] == 1
    assert metrics["outside_changed"] == 2
    assert metrics["outside_changed_by_at_least_24"] == 1


@pytest.mark.parametrize("box,feather", [((0, 0, 201, 100), 0), ((1, 1, 1, 4), 0), ((0, 0, 4, 4), 2)])
def test_invalid_region_stops_before_model_call(box, feather):
    model = SolidEdit()
    with pytest.raises(ValueError):
        repair_photo(Image.new("RGB", (200, 100)), region=RepairRegion(box, feather), prompt="Black cap", image_model=model)
    assert model.inputs is None


def test_wrong_provider_aspect_ratio_cannot_be_pasted():
    with pytest.raises(ImageResponseError, match="square"):
        repair_photo(Image.new("RGB", (200, 100)), region=RepairRegion((1, 1, 40, 40)),
                     prompt="Black cap", image_model=SolidEdit((100, 120)))


def test_fully_and_partly_protected_pixels_in_a_repair():
    source = Image.new("RGB", (20, 20), "black")
    protection = Image.new("L", source.size, 0)
    protection.putpixel((8, 8), 255)
    protection.putpixel((8, 9), 128)
    region = RepairRegion((5, 5, 15, 15), feather=0, protection_mask=protection)
    result = repair_photo(source, region=region, prompt="Change the drawing.", image_model=SolidEdit())
    assert result.image.getpixel((8, 8)) == (0, 0, 0)
    assert result.image.getpixel((8, 9)) == (5, 55, 90)
    assert result.image.getpixel((9, 8)) == (10, 110, 180)
    assert result.image.getpixel((4, 8)) == (0, 0, 0)


@pytest.mark.parametrize("mask", [Image.new("L", (19, 20)), Image.new("RGB", (20, 20))])
def test_invalid_protection_mask_fails_before_generation(mask):
    model = SolidEdit()
    with pytest.raises(ValueError, match="protection mask"):
        repair_photo(Image.new("RGB", (20, 20)), region=RepairRegion((0, 0, 20, 20), 0, mask),
                     prompt="Open the book.", image_model=model)
    assert model.inputs is None


def test_alignment_recovers_translation_while_ignoring_the_changed_target():
    size = (192, 128)
    noise = Random(5810).randbytes(size[0] * size[1])
    source = Image.frombytes("L", size, noise).convert("RGB")
    region = RepairRegion((106, 36, 146, 68), feather=0)
    context = region.context_box(size)
    candidate = ImageChops.offset(source.crop(context), 3, -2)
    left, top, right, bottom = region.box
    cx, cy = context[:2]
    candidate.paste("red", (left - cx + 3, top - cy - 2, right - cx + 3, bottom - cy - 2))
    image_model = Mock()
    image_model.generate.return_value = encode_png(candidate)

    result = repair_photo(source, region=region, prompt="Paint the rectangle red.",
                          image_model=image_model, align_crop=True)
    expected = source.copy()
    expected.paste("red", region.box)
    assert result.offset == (3, -2)
    assert result.image.tobytes() == expected.tobytes()
    unaligned = repair_photo(source, region=region, prompt="Paint the rectangle red.", image_model=image_model)
    assert unaligned.offset == (0, 0)
    assert unaligned.image.tobytes() != result.image.tobytes()


def test_alignment_uses_zero_offset_for_flat_or_insufficient_background():
    source = Image.new("RGB", (100, 100), "gray")
    region = RepairRegion((30, 30, 70, 70), feather=0)
    candidate = Image.new("RGB", (100, 100), "white")
    assert estimate_candidate_offset(source, candidate=candidate, region=region) == (0, 0)
    noise = Image.frombytes("L", (100, 100), Random(7).randbytes(10_000)).convert("RGB")
    almost_full = RepairRegion((5, 5, 95, 95))
    assert estimate_candidate_offset(noise, candidate=ImageChops.offset(noise, 1, 0), region=almost_full) == (0, 0)


def test_alignment_excludes_offsets_that_would_sample_padding():
    source = Image.frombytes("L", (100, 80), Random(10).randbytes(8000)).convert("RGB")
    region = RepairRegion((0, 4, 100, 65))
    candidate = ImageChops.offset(source.crop(region.context_box(source.size)), 3, 0)
    dx, _ = estimate_candidate_offset(source, candidate=candidate, region=region)
    assert dx == 0
    with pytest.raises(ValueError, match="valid image context"):
        composite_candidate(source, candidate=candidate, region=region, offset=(1, 0))
    with pytest.raises(ValueError, match="valid image context"):
        composite_candidate(source, candidate=candidate, region=region, offset=(0, 16))
