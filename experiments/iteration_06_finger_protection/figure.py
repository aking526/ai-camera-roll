"""Build the 16:9 presentation figure from the saved January results."""

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def font(size, bold=False):
    for name in (("Arial Bold.ttf" if bold else "Arial.ttf"),
                 ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def main():
    scores = json.loads((HERE / "results.json").read_text())["scores"]
    before, after = scores["rectangle"], scores["finger_protected"]
    canvas = Image.new("RGB", (1920, 1080), "#f7f5ed")
    draw = ImageDraw.Draw(canvas)
    ink, muted, green = "#162c28", "#455853", "#176354"

    def label(x, y, text, size, bold=False, color=ink):
        draw.text((x, y), text, font=font(size, bold), fill=color, anchor="lt")

    label(64, 38, "JANUARY   /   POST-MIDTERM ITERATION 2", 25, True, green)
    label(60, 84, "Protecting the fingers during a book repair", 70, True)
    label(64, 174, "Both repairs use the same saved edit. The second preserves the hands where they overlap the book.",
          31, color=muted)
    columns = [
        ("Original photograph", ROOT / "output/images/photos/000_year_1_month_01.png"),
        ("Before  /  Rectangular repair", ROOT / "demo_site/dist/repair-study/january/locked.png"),
        ("After  /  Fingers protected", HERE / "finger-protected.png"),
    ]
    width = 584
    for index, (heading, path) in enumerate(columns):
        x = 64 + index * 604
        label(x, 239, heading, 33, True, green if index == 2 else ink)
        with Image.open(path) as photo:
            for y, box in [(285, (112, 686, 665, 981)), (648, (239, 683, 489, 777))]:
                crop = photo.crop(box)
                height = round(width * crop.height / crop.width)
                canvas.paste(crop.resize((width, height), Image.Resampling.LANCZOS), (x, y))
    label(64, 611, "Fingertip detail", 25, True, muted)
    draw.line((64, 891, 1856, 891), fill="#aab7ae", width=2)

    metrics = [
        (f"{before['fixed_finger_patch_changed_24'] / 400:.0%} → {after['fixed_finger_patch_changed_24'] / 400:.0%}",
         "Changed in the 400-pixel finger patch"),
        (f"{before['hand_changed_24'] / before['hand_pixels']:.1%} → {after['hand_changed_24'] / after['hand_pixels']:.0%}",
         f"Changed across {before['hand_pixels']:,} traced hand pixels"),
        (f"{after['drawing_exact_match_to_previous_edit'] / after['drawing_pixels']:.0%}",
         f"Of {after['drawing_pixels']:,} drawing pixels kept exactly"),
    ]
    for index, (value, caption) in enumerate(metrics):
        x = 64 + index * 604
        label(x, 914, value, 54, True, green)
        label(x, 977, caption, 27, color=ink)
    label(64, 1030, "Finger and hand changes use a difference of 24+ in any RGB channel versus the original. The drawing is compared with the rectangular repair.",
          22, color=muted)
    canvas.save(HERE / "january-comparison.png")


if __name__ == "__main__":
    main()
