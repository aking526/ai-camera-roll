"""Build the class presentation from the project's saved photos and measurements."""

import json
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps
from reportlab import rl_config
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
FONT, BOLD = "Helvetica", "Helvetica-Bold"
for folder in (Path("/System/Library/Fonts/Supplemental"), Path("C:/Windows/Fonts")):
    for regular, bold in (("Arial.ttf", "Arial Bold.ttf"), ("arial.ttf", "arialbd.ttf")):
        if (folder / regular).is_file() and (folder / bold).is_file():
            pdfmetrics.registerFont(TTFont("ClassArial", str(folder / regular)))
            pdfmetrics.registerFont(TTFont("ClassArialBold", str(folder / bold)))
            FONT, BOLD = "ClassArial", "ClassArialBold"
            break


def text(c, x, y, value, size=20, *, bold=False, width=None):
    face = BOLD if bold else FONT
    limit = W - 40 - x if width is None else width
    if pdfmetrics.stringWidth(value, face, size) > limit:
        raise ValueError(f"Line too wide: {value}")
    c.setFont(face, size)
    c.drawString(x, H - y, value)


def title(c, value):
    text(c, 40, 64, value, size=36, bold=True)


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


def link(c, x, y, value, url):
    text(c, x, y, value)
    end = x + pdfmetrics.stringWidth(value, FONT, 20)
    c.setLineWidth(.7)
    c.line(x, H-y-4, end, H-y-4)
    c.linkURL(url, (x-2, H-y-8, end+2, H-y+20), relative=0, thickness=0)


def overview(c):
    title(c, "AI Camera Roll")
    text(c, 40, 108, "We turn a description of a fictional character into a story and a photo album.", 23)
    for x, path, caption in zip(
        (40, 338, 636), (ALBUM[0], ALBUM[2], ALBUM[4]),
        ("January in the studio", "May by the river", "October in the kitchen"), strict=True,
    ):
        photo(c, path, x, 132, 284, 168, center=(.5, .43))
        text(c, x, 325, caption, 17, width=284)
    text(c, 40, 377, "Why an album?", 24, bold=True)
    text(c, 40, 409, "Writers can use it to picture a character over time. We use it to test whether an image")
    text(c, 40, 435, "model keeps the same people and belongings recognizable as the setting changes.")
    text(c, 40, 472, "More albums could form a dataset for testing whether AI can infer a person’s routines from photos.", 18)
    text(c, 40, 514, "Ethan Wei, Alistair King and Tanay Tandon", 16)
    c.showPage()


def pipeline(c):
    title(c, "From one prompt to a camera roll")
    text(c, 40, 108, "Our prompt began", 20, bold=True)
    text(c, 239, 108, "“Maya is a 24-year-old architecture student in Philadelphia.”", 21)
    stages = (
        ("1. Write the story", "A language model imagines a year in Maya’s life."),
        ("2. Plan the photos", "It picks dated scenes and lists the people and", "objects that appear in each one."),
        ("3. Make the references", "The image model creates a portrait for each person", "and a reference picture for each recurring object."),
        ("4. Generate each photo", "We send the scene prompt and its references to", "the image model. Extra references go in a later pass."),
    )
    for y, (heading, *body) in zip((176, 252, 349, 447), stages, strict=True):
        text(c, 40, y, heading, 22, bold=True, width=467)
        for line, value in enumerate(body):
            text(c, 64, y+28+23*line, value, 18, width=443)
    text(c, 540, 157, "Two of the references for May", 18, bold=True, width=372)
    photo(c, REFS / "people/000_person_maya_input.png", 573, 169, 118, 118)
    photo(c, REFS / "objects/000_object_green_cap_input.png", 725, 169, 118, 118)
    text(c, 540, 325, "Generated May photo", 18, bold=True)
    photo(c, ALBUM[2], 540, 338, 380, 172, center=(.52, .39))
    c.showPage()


WINDOW = (676, 294, 971, 431)
TABLE = (617, 741, 891, 862)


def two_mugs(c):
    title(c, "A whole-photo edit added a second mug")
    text(c, 40, 108, "The October scene called for Maya’s blue mug on the windowsill.")
    edit = STUDY / "october/full-frame.png"
    photo(c, edit, 40, 133, 370, 370)
    for y, heading, crop in (
        (135, "The mug appeared on the windowsill.", (677, 288, 966, 422)),
        (325, "Jonah’s glass also became a blue mug.", TABLE),
    ):
        text(c, 449, y+19, heading, 21, width=465)
        photo(c, edit, 449, y+32, 350, 133, crop=crop)
    c.showPage()


def bounded(c, cases):
    title(c, "Iteration 1. Limit the edit to one area")
    text(c, 40, 108, "We marked the windowsill, let the model edit a wider crop, and pasted back only the marked area.", 18)
    sources = (PHOTOS / cases["october"]["source"], STUDY/"october/full-frame.png", STUDY/"october/locked.png")
    for x, heading, src in zip((136, 399, 662), ("Original photo", "Whole-photo edit", "Windowsill edit"), sources, strict=True):
        text(c, x, 161, heading, 19, bold=True)
        photo(c, src, x, 177, 252, 115, crop=WINDOW)
        photo(c, src, x, 306, 252, 115, crop=TABLE)
    text(c, 40, 242, "Window", 18)
    text(c, 40, 371, "Table", 18)
    if len(cases) != 3 or any(case["locked"]["outside_changed"] for case in cases.values()):
        raise ValueError("Recheck the three-scene preservation result.")
    text(c, 40, 474, "Jonah kept his glass. Across the three photos we tested, every pixel outside the marked", 20)
    text(c, 40, 501, "area matched the original.", 20)
    c.showPage()


def fingers(c, cases, scores):
    title(c, "Iteration 2. Protect the fingers inside the edit")
    text(c, 40, 107, "Opening Maya’s sketchbook changed her fingers too. We traced the hands on the original photo", 19)
    text(c, 40, 133, "and reused the same book edit.", 19)
    images = (PHOTOS / cases["january"]["source"], STUDY/"january/locked.png", HAND/"finger-protected.png")
    for x, heading, path in zip((40, 338, 636), ("Original photo", "Book edit", "Book edit with protection"), images, strict=True):
        text(c, x, 181, heading, 19, bold=True, width=284)
        photo(c, path, x, 194, 284, 132, crop=(116, 693, 659, 954))
        photo(c, path, x, 338, 284, 106, crop=(258, 684, 496, 778))
    def changed_percent(record):
        changed = record["hand_changed_24"] + record["blended_edge_changed_24"]
        return 100 * changed / (record["hand_pixels"] + record["blended_edge_pixels"])
    before = changed_percent(scores["rectangle"])
    after = changed_percent(scores["finger_protected"])
    text(c, 40, 485, f"On this photo, the share of changed pixels in the marked hand area fell from {before:.0f}% to {after:.0f}%.", 21)
    text(c, 40, 512, "Includes the blended edge. We counted a pixel if any color channel changed by at least 24 on a 0–255 scale.", 15)
    c.showPage()


def album_demo(c):
    title(c, "Maya’s camera roll")
    for i, (path, month) in enumerate(zip(ALBUM, ("January","February","May","August","October"), strict=True)):
        x = 40 + 178*i
        photo(c, path, x, 114, 168, 168)
        text(c, x, 308, month, 18)
    text(c, 40, 380, "Compare the two October edits and watch the glass beside Jonah’s bowl.", 22)
    link(c, 40, 446, "October’s kitchen", SITE+"repair.html#october")
    link(c, 322, 446, "January’s sketchbook", SITE+"repair.html#january")
    link(c, 640, 446, "Full album", SITE+"#album")
    c.showPage()


def main():
    cases = {v["id"]: v for v in json.loads((STUDY/"evidence.json").read_text())["cases"]}
    scores = json.loads((HAND/"results.json").read_text())["scores"]
    rl_config.useA85 = 0
    c = canvas.Canvas(str(HERE/"ai-camera-roll-demo.pdf"), pagesize=(W,H), invariant=1, initialFontName=FONT)
    c.setTitle("AI Camera Roll")
    c.setAuthor("Ethan Wei, Alistair King, Tanay Tandon")
    overview(c)
    pipeline(c)
    two_mugs(c)
    bounded(c, cases)
    fingers(c, cases, scores)
    album_demo(c)
    c.save()


if __name__ == "__main__":
    main()
