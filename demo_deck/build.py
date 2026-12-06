"""Build the five-minute class talk from Maya's saved photos and measurements."""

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
INK, MUTED, BLUE = "#202B32", "#4B5C66", "#255C85"
PAPER, WASH, LINE = "#FDFCF9", "#E8F1F6", "#C0D3DF"
FONT, BOLD = "Helvetica", "Helvetica-Bold"
for folder in (Path("/System/Library/Fonts/Supplemental"), Path("C:/Windows/Fonts")):
    for regular, bold in (("Arial.ttf", "Arial Bold.ttf"), ("arial.ttf", "arialbd.ttf")):
        if (folder / regular).is_file() and (folder / bold).is_file():
            pdfmetrics.registerFont(TTFont("ClassArial", str(folder / regular)))
            pdfmetrics.registerFont(TTFont("ClassArialBold", str(folder / bold)))
            FONT, BOLD = "ClassArial", "ClassArialBold"
            break


def text(c, x, y, value, size=20, *, bold=False, color=INK, width=None):
    font = BOLD if bold else FONT
    room = W - 35 - x if width is None else width
    if pdfmetrics.stringWidth(value, font, size) > room:
        raise ValueError(f"Line too wide: {value}")
    c.setFillColor(HexColor(color))
    c.setFont(font, size)
    c.drawString(x, H-y, value)


def tint(c, x, y, w, h, color):
    c.setFillColor(HexColor(color))
    c.rect(x, H-y-h, w, h, fill=1, stroke=0)


def rule(c, x1, x2, y):
    c.setStrokeColor(HexColor(LINE))
    c.setLineWidth(.8)
    c.line(x1, H-y, x2, H-y)


def photo(c, path, x, y, w, h, *, crop=None, center=(.5, .5)):
    with Image.open(path) as original:
        frame = original.convert("RGB")
        if crop:
            frame = frame.crop(crop)
        frame = ImageOps.fit(frame, (round(w*2), round(h*2)), Image.Resampling.LANCZOS, centering=center)
        stream = BytesIO()
        frame.save(stream, format="JPEG", quality=95, subsampling=0)
        stream.seek(0)
        c.drawImage(ImageReader(stream), x, H-y-h, w, h)


def link(c, x, y, value, url, size=19):
    text(c, x, y, value, size, color=BLUE)
    end = x + pdfmetrics.stringWidth(value, FONT, size)
    c.setStrokeColor(HexColor(BLUE))
    c.setLineWidth(.8)
    c.line(x, H-y-4, end, H-y-4)
    c.linkURL(url, (x-2, H-y-8, end+2, H-y+size), relative=0, thickness=0)


def overview(c):
    tint(c, 0, 0, W, H, PAPER)
    text(c, 38, 72, "AI Camera Roll", 51, bold=True, color=BLUE)
    text(c, 610, 68, "Ethan Wei, Alistair King and Tanay Tandon", 16, color=MUTED)
    text(c, 41, 119, "We wrote three sentences about Maya. Our program turned her fictional year into five photos.", 21)
    for x, path, caption in zip((40,338,636), (ALBUM[0],ALBUM[2],ALBUM[4]),
                               ("January in the studio", "May by the river", "October at home"), strict=True):
        photo(c, path, x, 149, 284, 194, center=(.5,.44))
        text(c, x, 369, caption, 18, color=MUTED)
    tint(c, 0, 400, W, 140, WASH)
    text(c, 40, 443, "A writer could keep this album beside a draft. We used it to check whether Maya and", 21)
    text(c, 40, 471, "her belongings stayed recognizable when we edited a scene.", 21)
    text(c, 40, 512, "A larger dataset of albums could test whether AI can pick out a character’s routines from photos.", 17, color=MUTED)
    c.showPage()


def pipeline(c):
    tint(c, 0, 0, W, H, PAPER)
    text(c, 39, 63, "How we made Maya’s five photos", 38, bold=True)
    tint(c, 40, 88, 880, 53, WASH)
    text(c, 53, 121, "Our prompt began", 17, bold=True, color=BLUE)
    text(c, 224, 122, "“Maya is a 24-year-old architecture student in Philadelphia.”", 22)
    text(c, 40, 186, "1. Write Maya’s story", 22, bold=True)
    text(c, 40, 217, "A language model gives her a year of events,", 18)
    text(c, 40, 242, "including a long bike ride after her studio review.", 18)
    text(c, 500, 186, "2. Pick the photos", 22, bold=True)
    text(c, 500, 217, "It plans a scene for each date. In May, Maya", 18)
    text(c, 500, 242, "meets Jonah by the river after her ride.", 18)
    rule(c, 40, 920, 264)
    text(c, 40, 304, "3. Make reference pictures", 22, bold=True)
    text(c, 500, 304, "4. Generate each scene", 22, bold=True)
    photo(c, REFS/"people/000_person_maya_input.png", 40, 326, 112, 112)
    photo(c, REFS/"objects/000_object_green_cap_input.png", 159, 326, 112, 112)
    text(c, 40, 464, "We reuse the portrait and cap in later scenes.", 18)
    photo(c, ALBUM[2], 500, 323, 420, 119, center=(.52,.38))
    text(c, 500, 464, "The image model gets the scene and its references.", 17)
    text(c, 40, 516, "If the references don’t all fit in one call, the next pass edits the first photo with the rest.", 17, color=MUTED)
    c.showPage()


WINDOW = (676,294,971,431)
TABLE = (617,741,891,862)


def two_mugs(c):
    tint(c, 0, 0, W, H, PAPER)
    text(c, 40, 64, "Where did the second mug come from?", 38, bold=True)
    text(c, 40, 105, "We asked the model to put Maya’s blue mug on the windowsill.", 22)
    edit = STUDY/"october/full-frame.png"
    left, top, side = 40, 135, 368
    photo(c, edit, left, top, side, side)
    # Show where each enlarged detail comes from in the full photograph.
    for crop in (WINDOW, TABLE):
        x0, y0, x1, y1 = crop
        for color, weight in (("#FFFFFF", 3.6), (BLUE, 1.7)):
            c.setStrokeColor(HexColor(color))
            c.setLineWidth(weight)
            c.rect(left+side*x0/1024, H-top-side*y1/1024,
                   side*(x1-x0)/1024, side*(y1-y0)/1024, fill=0)
    for y, crop, caption in ((129,WINDOW,"It put one on the sill."),
                             (325,TABLE,"It turned Jonah’s glass into a mug, too.")):
        photo(c, edit, 449, y, 366, 158, crop=crop)
        text(c, 449, y+184, caption, 21)
    c.showPage()


def bounded(c, cases):
    tint(c, 0, 0, W, H, PAPER)
    text(c, 40, 43, "First iteration", 17, bold=True, color=BLUE)
    text(c, 39, 92, "We drew a box around the windowsill", 36, bold=True)
    text(c, 40, 131, "We sent a close-up of the sill and its surroundings. We pasted back only what fit inside the box.", 19)
    xs = (135,398,661)
    tint(c, 651, 155, 273, 260, WASH)
    images = (PHOTOS/cases["october"]["source"], STUDY/"october/full-frame.png", STUDY/"october/locked.png")
    for i, (x, heading, path) in enumerate(zip(xs, ("Original photo","Whole-photo edit","Windowsill edit"), images, strict=True)):
        text(c, x, 185, heading, 19, bold=True, color=BLUE if i == 2 else INK)
        photo(c, path, x, 199, 251, 92, crop=WINDOW)
        photo(c, path, x, 305, 251, 96, crop=TABLE)
    text(c, 39, 252, "Window", 18, color=MUTED)
    text(c, 39, 361, "Table", 18, color=MUTED)
    if len(cases) != 3 or any(v["locked"]["outside_changed"] for v in cases.values()):
        raise ValueError("Recheck the three-scene preservation result.")
    text(c, 40, 463, "Jonah kept his glass.", 27, bold=True)
    text(c, 40, 498, "In all three photos we tested, every pixel outside the box matched the original.", 21)
    c.showPage()


def fingers(c, cases, scores):
    tint(c, 0, 0, W, H, PAPER)
    text(c, 40, 42, "Second iteration", 17, bold=True, color=BLUE)
    text(c, 39, 89, "The book opened, but a fingertip nearly disappeared", 34, bold=True)
    text(c, 40, 126, "We traced Maya’s hands on the original and put them back over the same drawing.", 20)
    imgs = (PHOTOS/cases["january"]["source"], STUDY/"january/locked.png", HAND/"finger-protected.png")
    tint(c, 627, 147, 302, 329, WASH)
    for i, (x, heading, im) in enumerate(zip((40,338,636), ("Original photo", "First book edit", "With hands protected"), imgs, strict=True)):
        text(c, x, 177, heading, 19, bold=True, color=BLUE if i == 2 else INK)
        photo(c, im, x, 194, 284, 127, crop=(116,693,659,954))
        photo(c, im, x, 330, 284, 96, crop=(236,679,544,785))
    text(c, 40, 449, "Pixels that changed in", 18)
    text(c, 40, 471, "the marked hand area", 18)
    for x, key in ((338,"rectangle"),(636,"finger_protected")):
        s = scores[key]
        portion = (s["hand_changed_24"] + s["blended_edge_changed_24"]) / (s["hand_pixels"] + s["blended_edge_pixels"])
        text(c, x, 464, f"{portion:.0%}", 34, bold=True, color=BLUE if key == "finger_protected" else INK)
    text(c, 40, 512, "January photo, including the blended edge. A pixel counts if any color channel changes by at least 24 out of 255.", 15, color=MUTED)
    c.showPage()


def album_demo(c):
    tint(c, 0, 0, W, H, PAPER)
    text(c, 39, 76, "Maya’s camera roll", 45, bold=True)
    for i, (path, month) in enumerate(zip(ALBUM, ("January","February","May","August","October"), strict=True)):
        x = 40 + i*178
        photo(c, path, x, 118, 168, 168)
        text(c, x, 315, month, 19, color=MUTED)
    tint(c, 0, 360, W, 180, WASH)
    text(c, 40, 412, "Watch the glass by Jonah’s bowl as we switch between edits.", 25)
    link(c, 40, 475, "Open October’s kitchen", SITE+"repair.html#october", 21)
    link(c, 350, 475, "January’s sketchbook", SITE+"repair.html#january")
    link(c, 660, 475, "Full album", SITE+"#album")
    c.showPage()


def main():
    cases = {v["id"]:v for v in json.loads((STUDY/"evidence.json").read_text())["cases"]}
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
