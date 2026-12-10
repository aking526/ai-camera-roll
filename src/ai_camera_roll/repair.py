"""Apply an image-model edit to a bounded region of a finished photo."""

from dataclasses import dataclass
from io import BytesIO
from statistics import pstdev

from PIL import Image, ImageChops, ImageDraw, ImageOps

from .images import ImageModel, ImageResponseError

Box = tuple[int, int, int, int]


def read_rgb(content: bytes) -> Image.Image:
    with Image.open(BytesIO(content)) as source:
        return ImageOps.exif_transpose(source).convert("RGB")


def encode_png(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


@dataclass(frozen=True)
class RepairRegion:
    """Source pixel coordinates in (left, top, right, bottom) order, right/bottom exclusive."""

    box: Box
    feather: int = 12
    protection_mask: Image.Image | None = None  # Source-sized grayscale. White keeps the original.

    def validate(self, size: tuple[int, int]) -> None:
        left, top, right, bottom = self.box
        width, height = size
        if not all(type(value) is int for value in (*self.box, self.feather)):
            raise ValueError("Region coordinates and feather must be integers.")
        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise ValueError("The repair region must lie inside the source image.")
        if not 0 <= self.feather <= (min(right - left, bottom - top) - 1) // 2:
            raise ValueError("Feather must be nonnegative and less than half the shorter edge.")
        if self.protection_mask is not None and (
            self.protection_mask.mode != "L" or self.protection_mask.size != size
        ):
            raise ValueError("The protection mask must be grayscale and match the source dimensions.")

    def context_box(self, size: tuple[int, int]) -> Box:
        self.validate(size)
        left, top, right, bottom = self.box
        # Include nearby geometry and light as context. A wide target may need
        # padding on the short side of the source (Pillow pads crops with black).
        target_side = max(right - left, bottom - top)
        side = max(target_side, min(min(size), max(256, round(target_side * 1.4))))
        x = max(min((left + right - side) // 2, size[0] - side), 0)
        y = max(min((top + bottom - side) // 2, size[1] - side), 0)
        return x, y, x + side, y + side


@dataclass(frozen=True)
class RepairResult:
    image: Image.Image
    candidate: Image.Image
    context_box: Box
    offset: tuple[int, int] = (0, 0)


def repair_photo(
    source: Image.Image,
    *,
    region: RepairRegion,
    prompt: str,
    image_model: ImageModel,
    references: tuple[bytes, ...] = (),
    align_crop: bool = False,
) -> RepairResult:
    """Send a context crop for editing and paste back only the selected pixels."""
    context_box = region.context_box(source.size)
    if not prompt.strip():
        raise ValueError("Repair prompt must not be empty.")
    source = source.convert("RGB")
    context = source.crop(context_box)
    candidate = read_rgb(image_model.generate(
        prompt, references=(encode_png(context), *references),
    ))
    offset = estimate_candidate_offset(source, candidate=candidate, region=region) if align_crop else (0, 0)
    output = composite_candidate(source, candidate=candidate, region=region, offset=offset)
    return RepairResult(output, candidate, context_box, offset)


def _fit_candidate(candidate: Image.Image, context: Box) -> Image.Image:
    if candidate.width != candidate.height:
        raise ImageResponseError("The provider must return a square repair candidate.")
    x, y, right, bottom = context
    return candidate.convert("RGB").resize((right - x, bottom - y), Image.Resampling.LANCZOS)


def estimate_candidate_offset(
    source: Image.Image, *, candidate: Image.Image, region: RepairRegion
) -> tuple[int, int]:
    """Find an integer sampling offset using luminance outside the intended edit.

    A positive dx samples the candidate farther right, moving its content left.
    All shifts use the same source grid and stay inside the real image context.
    """
    context = region.context_box(source.size)
    x, y, right, bottom = context
    fitted = _fit_candidate(candidate, context)
    source_values = source.convert("RGB").crop(context).convert("L").tobytes()
    candidate_values = fitted.convert("L").tobytes()
    valid_right, valid_bottom = min(right, source.width), min(bottom, source.height)
    left, top, box_right, box_bottom = region.box
    radius = 4
    samples = []
    for sy in range(y + radius, valid_bottom - radius, 2):
        for sx in range(x + radius, valid_right - radius, 2):
            if left - radius <= sx < box_right + radius and top - radius <= sy < box_bottom + radius:
                continue
            index = (sy - y) * fitted.width + sx - x
            samples.append((index, source_values[index]))
    if len(samples) < 128 or pstdev(value for _, value in samples) < 5:
        return (0, 0)

    scores = []
    for dx in range(max(-radius, x - left), min(radius, valid_right - box_right) + 1):
        for dy in range(max(-radius, y - top), min(radius, valid_bottom - box_bottom) + 1):
            shift = dy * fitted.width + dx
            # Every shift uses the same denominator, so total error ranks the means.
            error = sum(abs(value - candidate_values[index + shift]) for index, value in samples)
            scores.append((error, dx * dx + dy * dy, dx, dy))
    _, _, dx, dy = min(scores)
    return dx, dy


def composite_candidate(
    source: Image.Image, *, candidate: Image.Image, region: RepairRegion, offset: tuple[int, int] = (0, 0)
) -> Image.Image:
    """Paste a saved edit, adding the sampling offset in fitted-candidate pixels."""
    context = region.context_box(source.size)
    x, y, context_right, context_bottom = context
    fitted = _fit_candidate(candidate, context)
    left, top, right, bottom = region.box
    dx, dy = offset
    if type(dx) is not int or type(dy) is not int:
        raise ValueError("The sampling offset must be an integer pixel translation.")
    if not (x <= left + dx and right + dx <= min(context_right, source.width)
            and y <= top + dy and bottom + dy <= min(context_bottom, source.height)):
        raise ValueError("The sampling offset moves the target outside the valid image context.")
    patch = fitted.crop((left - x + dx, top - y + dy, right - x + dx, bottom - y + dy))

    # Fade inward only. Paste never samples or writes outside region.box.
    mask = Image.new("L", patch.size)
    draw = ImageDraw.Draw(mask)
    for inset in range(region.feather + 1):
        draw.rectangle(
            (inset, inset, patch.width - 1 - inset, patch.height - 1 - inset),
            fill=round(255 * (inset + 1) / (region.feather + 1)),
        )
    if region.protection_mask is not None:
        editable = ImageOps.invert(region.protection_mask.crop(region.box))
        mask = ImageChops.multiply(mask, editable)
    output = source.convert("RGB")
    output.paste(patch, (left, top), mask)
    return output


def measure_change(source: Image.Image, edited: Image.Image, region: RepairRegion) -> dict:
    """Count pixels with any RGB channel change, by membership in the repair box."""
    region.validate(source.size)
    if source.size != edited.size:
        raise ValueError("Pixel comparison requires equal image dimensions.")
    difference = ImageChops.difference(source.convert("RGB"), edited.convert("RGB"))
    red, green, blue = difference.split()
    maximum_channel = ImageChops.lighter(ImageChops.lighter(red, green), blue)
    left, top, right, bottom = region.box
    inside_pixels = (right - left) * (bottom - top)
    image_pixels = source.width * source.height
    inside_histogram = maximum_channel.crop(region.box).histogram()
    total_histogram = maximum_channel.histogram()
    inside_changed = inside_pixels - inside_histogram[0]
    total_changed = image_pixels - total_histogram[0]
    return {
        "inside_changed": inside_changed,
        "outside_changed": total_changed - inside_changed,
        "outside_pixels": image_pixels - inside_pixels,
        "outside_changed_by_at_least_24": sum(total_histogram[24:]) - sum(inside_histogram[24:]),
    }
