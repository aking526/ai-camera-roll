"""Build the offline class presentation from the saved photos and measurements."""

import json
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps
from reportlab import rl_config
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PHOTOS = ROOT / "output/images/photos"
REFS = ROOT / "output/images/references"
STUDY = ROOT / "demo_site/dist/repair-study"
HAND = ROOT / "experiments/iteration_06_finger_protection"
ALBUM = sorted(PHOTOS.glob("*_year_1_month_*.png"))
SITE = "http://127.0.0.1:5812/"
W, H = 960, 540
PAPER, INK, BLUE, MUTED = "#FAF7EF", "#221F1D", "#263F84", "#4F4B46"
NIGHT, LIGHT = "#16213A", "#F9F4E7"
GEORGIA = Path("/System/Library/Fonts/Supplemental")
# Georgia is supplied by macOS. The bundled PDF serif faces keep Linux builds portable.
SERIF, ITALIC = "Times-Roman", "Times-Italic"
if all((GEORGIA / f).is_file() for f in ("Georgia.ttf", "Georgia Italic.ttf")):
    for name, path in (("Album", "Georgia.ttf"), ("AlbumItalic", "Georgia Italic.ttf")):
        pdfmetrics.registerFont(TTFont(name, str(GEORGIA / path)))
    SERIF, ITALIC = "Album", "AlbumItalic"


def label(c, x, baseline, value, size, *, color=INK, italic=False, width=None):
    font = ITALIC if italic else SERIF
    if width and pdfmetrics.stringWidth(value, font, size) > width:
        raise ValueError(f"Text exceeds its planned width: {value!r}")
    c.setFont(font, size)
    c.setFillColor(HexColor(color))
    c.drawString(x, H - baseline, value)


def fill(c, x, y, w, h, color):
    c.setFillColor(HexColor(color))
    c.rect(x, H - y - h, w, h, stroke=0, fill=1)


def photo(c, path, x, y, w, h, *, crop=None, center=(.5, .5)):
    with Image.open(path) as original:
        frame = original.convert("RGB")
        if crop:
            frame = frame.crop(crop)
        frame = ImageOps.fit(frame, (round(w * 2), round(h * 2)),
                             Image.Resampling.LANCZOS, centering=center)
        stream = BytesIO()
        frame.save(stream, format="JPEG", quality=95, subsampling=0)
        stream.seek(0)
        c.drawImage(ImageReader(stream), x, H-y-h, w, h)


def link(c, x, baseline, title, url, size=19, color=BLUE):
    label(c, x, baseline, title, size, color=color)
    length = pdfmetrics.stringWidth(title, SERIF, size)
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(.8)
    c.line(x, H-baseline-4, x+length, H-baseline-4)
    c.linkURL(url, (x-3, H-baseline-8, x+length+3, H-baseline+size), relative=0, thickness=0)


def cover(c):
    # Keep the two seated faces and the bicycles in this wide cut of the picnic photo.
    photo(c, ALBUM[3], 0, 0, W, 367, crop=(0, 142, 1024, 534))
    fill(c, 0, 367, W, 173, PAPER)
    label(c, 37, 453, "AI Camera Roll", 77, width=583)
    label(c, 41, 500, "Five photographs from a year we invented.", 25, italic=True)
    for i, name in enumerate(("Ethan Wei", "Alistair King", "Tanay Tandon")):
        label(c, 775, 417 + i*30, name, 19, width=148)
    c.showPage()


def make_album(c):
    fill(c, 0, 0, W, H, PAPER)
    photo(c, ALBUM[2], 474, 0, 486, 540, center=(.54,.52))
    label(c, 39, 68, "How we made", 46)
    label(c, 39, 120, "Maya’s album", 46)
    label(c, 41, 178, "“Maya is a 24-year-old architecture", 21, italic=True)
    label(c, 41, 206, "student in Philadelphia.”", 21, italic=True)
    label(c, 42, 258, "A language model planned the scenes.", 20, width=410)
    label(c, 42, 285, "We reused reference photos so Maya", 20, width=410)
    label(c, 42, 312, "and her things would look familiar.", 20, width=410)
    photo(c, REFS / "people/000_person_maya_input.png", 42, 345, 116, 116)
    photo(c, REFS / "objects/000_object_green_cap_input.png", 175, 345, 116, 116)
    label(c, 42, 491, "Maya", 18, italic=True)
    label(c, 175, 491, "Her green cap", 18, italic=True)
    fill(c, 485, 489, 215, 36, NIGHT)
    label(c, 496, 514, "May, by the Schuylkill", 17, color=LIGHT, italic=True)
    c.showPage()


WINDOW = (676, 294, 971, 431)
TABLE = (617, 741, 891, 862)


def two_mugs(c):
    fill(c, 0, 0, W, H, NIGHT)
    edit = STUDY / "october/full-frame.png"
    photo(c, edit, 0, 0, 491, H)
    label(c, 524, 67, "October, chili night", 24, color=LIGHT, italic=True)
    label(c, 521, 139, "We asked for", 55, color=LIGHT)
    label(c, 521, 201, "one blue mug.", 55, color=LIGHT)
    label(c, 524, 255, "The model put one on the windowsill.", 20, color=LIGHT, width=404)
    label(c, 524, 284, "It also replaced Jonah’s glass.", 20, color=LIGHT, width=404)
    photo(c, edit, 524, 322, 194, 128, crop=(707, 289, 899, 416))
    photo(c, edit, 730, 322, 194, 128, crop=(655, 718, 847, 845))
    label(c, 524, 483, "Windowsill", 20, color=LIGHT, italic=True)
    label(c, 730, 483, "Jonah’s table", 20, color=LIGHT, italic=True)
    c.showPage()


def bounded(c, cases):
    fill(c, 0, 0, W, H, PAPER)
    label(c, 37, 42, "First change, October photo", 19, italic=True, color=BLUE)
    label(c, 35, 99, "We limited the edit to the windowsill", 45, width=891)
    label(c, 39, 140, "The model edited a close-up. We blended only the marked area back into the photo.", 20, width=884)
    x_positions = (139, 402, 665)
    sources = (PHOTOS/cases["october"]["source"], STUDY/"october/full-frame.png", STUDY/"october/locked.png")
    for x, heading, src in zip(x_positions, ("Original photo", "Whole-photo edit", "Windowsill only"), sources, strict=True):
        label(c, x, 187, heading, 19, italic=True)
        photo(c, src, x, 200, 250, 110, crop=WINDOW)
        photo(c, src, x, 322, 250, 110, crop=TABLE)
    label(c, 38, 264, "Window", 19, italic=True)
    label(c, 38, 385, "Table", 19, italic=True)
    exact = sum(v["locked"]["outside_changed"] == 0 for v in cases.values())
    if exact != len(cases) or len(cases) != 3:
        raise ValueError("Recheck the three-scene preservation claim.")
    label(c, 39, 491, "In all three scenes we tried, every pixel outside the rectangle stayed the same.", 23, color=BLUE, width=875)
    c.showPage()


def fingers(c, cases, scores):
    fill(c, 0, 0, W, H, PAPER)
    label(c, 37, 42, "Second change, January photo", 19, italic=True, color=BLUE)
    label(c, 35, 99, "The sketchbook edit redrew her fingers", 43, width=890)
    label(c, 39, 139, "We traced the hands on the original photo and used the same book edit a second time.", 20, width=884)
    imgs = (PHOTOS / cases["january"]["source"], STUDY / "january/locked.png", HAND / "finger-protected.png")
    for x, head, path in zip((38,340,642), ("Original photo", "Book repair", "With hands protected"), imgs, strict=True):
        label(c, x, 181, head, 20, italic=True)
        photo(c, path, x, 195, 279, 134, crop=(116, 693, 659, 954))
        photo(c, path, x, 338, 279, 110, crop=(258, 684, 496, 778))
    old, new = scores["rectangle"], scores["finger_protected"]
    def changed_percent(rec):
        return 100 * (rec["hand_changed_24"] + rec["blended_edge_changed_24"]) / (rec["hand_pixels"] + rec["blended_edge_pixels"])
    label(c, 38, 489, f"Changed pixels fell from {changed_percent(old):.0f}% to {changed_percent(new):.0f}% of the marked hand area.", 23, color=BLUE, width=890)
    label(c, 39, 519, "We included the soft edge. A pixel counted if any color channel changed by at least 24 on a 0–255 scale.", 15, color=MUTED, width=890)
    c.showPage()


def album_demo(c):
    fill(c, 0, 0, W, H, NIGHT)
    x = 0
    for p, month in zip(ALBUM, ("January","February","May","August","October"), strict=True):
        photo(c, p, x, 40, 189, 189)
        label(c, x+14, 256, month, 17, italic=True, color=LIGHT)
        x += 193
    label(c, 36, 360, "Open Maya’s camera roll", 55, color=LIGHT, width=873)
    label(c, 41, 408, "Watch the glass beside Jonah’s bowl as the slider moves.", 23, italic=True, color=LIGHT)
    link(c, 41, 483, "October’s kitchen", SITE + "repair.html#october", 23, LIGHT)
    link(c, 294, 483, "January’s sketchbook", SITE + "repair.html#january", 23, LIGHT)
    link(c, 608, 483, "The whole album", SITE + "#album", 23, LIGHT)
    c.showPage()


def main():
    evidence = json.loads((STUDY/"evidence.json").read_text())
    cases = {v["id"]: v for v in evidence["cases"]}
    scores = json.loads((HAND/"results.json").read_text())["scores"]
    rl_config.useA85 = 0
    c = canvas.Canvas(str(HERE/"ai-camera-roll-demo.pdf"), pagesize=(W,H), invariant=1)
    c.setTitle("AI Camera Roll")
    c.setAuthor("Ethan Wei, Alistair King, Tanay Tandon")
    cover(c)
    make_album(c)
    two_mugs(c)
    bounded(c, cases)
    fingers(c, cases, scores)
    album_demo(c)
    c.save()


if __name__ == "__main__":
    main()
