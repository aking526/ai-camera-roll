"""Build the 16:9 demo PDF from the saved album and repair evidence."""

import json
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps
from reportlab import rl_config
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen import canvas

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PHOTOS = ROOT / "output/images/photos"
STUDY = ROOT / "demo_site/dist/repair-study"
EVALUATION = ROOT / "evaluation/results"
W, H = 960, 540
PAPER = "#F4F3EC"
FOREST = "#182D29"
MUTED = "#465652"
RUST = "#9D4B34"
RULE = "#C9CEC1"
PALE = "#D2DFC7"
WHITE = "#F9F8EF"
URL = "http://127.0.0.1:5812/repair.html#october"


def text(c, x, y, value, *, size=18, font="Helvetica", color=FOREST, max_width=None):
    if max_width is not None and stringWidth(value, font, size) > max_width:
        raise ValueError(f"Text exceeds its layout width: {value}")
    c.setFillColor(HexColor(color))
    c.setFont(font, size)
    c.drawString(x, H - y, value)


def lines(c, x, y, values, *, leading=24, **style):
    for index, value in enumerate(values):
        text(c, x, y + index * leading, value, **style)


def rect(c, x, y, width, height, color):
    c.setFillColor(HexColor(color))
    c.rect(x, H - y - height, width, height, fill=1, stroke=0)


def rule(c, x1, x2, y, color=RULE):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(.65)
    c.line(x1, H - y, x2, H - y)


def image(c, path, x, y, width, height, *, crop=None, center=(.5, .5)):
    with Image.open(path) as source:
        visible = source.convert("RGB")
        if crop:
            visible = visible.crop(crop)
        visible = ImageOps.fit(visible, (round(width * 2), round(height * 2)), centering=center,
                               method=Image.Resampling.LANCZOS)
        encoded = BytesIO()
        visible.save(encoded, format="JPEG", quality=93, subsampling=0, optimize=True)
        encoded.seek(0)
        c.drawImage(ImageReader(encoded), x, H - y - height, width, height)


def outline(c, x, y, width, height, *, color="#FFE581", dashed=True):
    c.saveState()
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(1.35)
    if dashed:
        c.setDash(4, 3)
    c.rect(x, H - y - height, width, height, fill=0, stroke=1)
    c.restoreState()


def page(c, title):
    rect(c, 0, 0, W, H, PAPER)
    text(c, 50, 82, title, size=37, font="Helvetica-Bold", max_width=860)


def footer(c, page_number, caption):
    rule(c, 50, 910, 497)
    text(c, 50, 517, caption, size=10, color=MUTED, max_width=810)
    text(c, 875, 517, f"{page_number:02} / 08", size=10, color=MUTED)
    c.showPage()


def cover(c):
    rect(c, 0, 0, W, H, FOREST)
    image(c, STUDY / "may/locked.png", 470, 0, 490, H, center=(.48, .5))
    text(c, 50, 71, "CIS 5810  /  GROUP 30", size=12, font="Helvetica-Bold", color=PALE)
    lines(c, 50, 205, ("AI Camera", "Roll"), leading=68, size=68,
          font="Helvetica-Bold", color=WHITE, max_width=410)
    text(c, 53, 327, "A fictional year in photographs", size=21, color=PALE)
    rule(c, 52, 421, 398, "#60736C")
    text(c, 53, 426, "Ethan Wei, Alistair King, Tanay Tandon", size=15, color=WHITE)
    text(c, 53, 456, "December 2026", size=13, font="Helvetica-Oblique", color=PALE)
    text(c, 53, 512, "Cover image from Maya’s synthetic album", size=9, color=PALE)
    c.showPage()


def album(c):
    page(c, "Five photos from one fictional year")
    lines(c, 50, 120, (
        "Maya Chen studies architecture in Philadelphia. Her story gives the generator dated scenes",
        "and a shared cast of people and objects. Each scene uses the references it needs.",
    ), leading=23, size=17.5, color=MUTED, max_width=860)
    entries = (
        ("000_year_1_month_01.png", "January", "Late at the architecture studio"),
        ("001_year_1_month_02.png", "February", "Dinner on the coffee table"),
        ("003_year_1_month_08.png", "August", "A birthday in Penn Treaty Park"),
    )
    for index, (file, month, caption) in enumerate(entries):
        x = 50 + 292 * index
        image(c, PHOTOS / file, x, 170, 276, 247, center=(.5, .4))
        text(c, x, 443, month, size=15, font="Helvetica-Bold")
        text(c, x, 467, caption, size=15, color=MUTED)
    footer(c, 2, "Source  /  Maya’s saved story, camera roll and generation manifest")


def full_frame(c, october):
    page(c, "A mug edit can change the whole photo")
    text(c, 50, 120, "The October brief calls for Maya’s chipped blue mug on the windowsill.",
         size=18, color=MUTED, max_width=860)
    examples = (("Original photo", PHOTOS / october["source"]),
                ("Full-frame edit", STUDY / "october/full-frame.png"))
    for index, (label, path) in enumerate(examples):
        x = 50 + 303 * index
        image(c, path, x, 148, 287, 287)
        text(c, x, 461, label, size=15, font="Helvetica-Bold")
        outline(c, x + 287 * 695 / 1024, 148 + 287 * 287 / 1024, 287 * 249 / 1024, 287 * 144 / 1024)
        if index:
            outline(c, x + 287 * 690 / 1024, 148 + 287 * 769 / 1024, 287 * 127 / 1024, 287 * 103 / 1024,
                    color="#FFF2D8", dashed=False)
    text(c, 675, 181, "The edit adds a mug", size=21, font="Helvetica-Bold")
    lines(c, 675, 213, ("A blue mug appears", "on the windowsill."), size=17, color=MUTED)
    rule(c, 675, 909, 264)
    text(c, 675, 296, "It also adds a second", size=21, font="Helvetica-Bold")
    lines(c, 675, 328, ("The glass beside Jonah", "also becomes a blue mug."), size=17, color=MUTED)
    footer(c, 3, "Source  /  October full-frame control, generated with Gemini 3.1 Flash Image via OpenRouter")


def method(c, january):
    page(c, "Only the selected region goes back")
    text(c, 50, 120, "The model sees nearby context. The repair code decides where the edit can take effect.",
         size=17.5, color=MUTED, max_width=860)
    columns = (50, 342, 634)
    titles = ("Choose the repair area", "Generate an edited crop", "Blend into the original")
    notes = (
        ("Mark the closed sketchbook.", "Send a wider crop for context."),
        ("Supply the black hardcover", "reference with the crop."),
        ("Paste inside the rectangle.", "Keep the rest of the photo intact."),
    )
    context = january["context_box"]
    photo = PHOTOS / january["source"]
    image(c, photo, columns[0] + 10, 149, 256, 256)
    left, top, right, bottom = january["box"]
    scale = 256 / 1024
    outline(c, columns[0] + 10 + left * scale, 149 + top * scale,
            (right - left) * scale, (bottom - top) * scale)
    image(c, STUDY / "january/local-candidate.png", columns[1] + 10, 149, 256, 256)
    image(c, STUDY / "january/locked.png", columns[2] + 10, 149, 256, 256)
    for x, title, note in zip(columns, titles, notes, strict=True):
        text(c, x, 430, title, size=17, font="Helvetica-Bold", max_width=276)
        lines(c, x, 453, note, leading=17, size=13.5, color=MUTED, max_width=276)
    footer(c, 4, f"Source  /  January repair. The square crop includes {context[2] - context[0]} pixels per side in the original.")


def details(c, cases):
    page(c, "Three details from Maya’s story")
    for index, (item, label) in enumerate(zip(cases, ("January  /  Sketchbook", "May  /  Bike grease", "October  /  Blue mug"), strict=True)):
        x = 92 + 275 * index
        text(c, x, 128, label, size=17, font="Helvetica-Bold", max_width=246)
        left, top, right, bottom = item["box"]
        margins = ((20, 18), (9, 13), (24, 13))
        dx, dy = margins[index]
        crop = (max(0, left - dx), max(0, top - dy), min(1024, right + dx), min(1024, bottom + dy))
        image(c, PHOTOS / item["source"], x, 145, 256, 144, crop=crop)
        image(c, STUDY / item["id"] / "locked.png", x, 303, 256, 144, crop=crop)
    text(c, 49, 213, "Before", size=11, font="Helvetica-Bold", color=MUTED)
    text(c, 49, 371, "After", size=11, font="Helvetica-Bold", color=MUTED)
    text(c, 92, 473, "Open the book", size=14, color=MUTED)
    text(c, 367, 473, "Mark the brim", size=14, color=MUTED)
    text(c, 642, 473, "Set the mug on the sill", size=14, color=MUTED)
    footer(c, 5, "Source  /  Original and region-locked crops from the three saved cases")


def results(c, cases):
    page(c, "Every pixel outside the box stayed fixed")
    text(c, 51, 120, "Three scenes. One model. One output per method per scene.",
         size=18, color=MUTED, max_width=860)
    text(c, 47, 303, "0", size=138, font="Helvetica-Bold")
    lines(c, 53, 341, ("pixels changed outside the box", "across the three locked repairs."),
          leading=23, size=17.5, color=MUTED)
    edge = 456
    text(c, edge, 184, "Pixels outside the box with a change of 24+ levels", size=16,
         font="Helvetica-Bold", max_width=452)
    text(c, 654, 222, "Full-frame", size=14, font="Helvetica-Bold", color=RUST)
    text(c, 805, 222, "Region-locked", size=14, font="Helvetica-Bold")
    for index, (item, month) in enumerate(zip(cases, ("January", "May", "October"), strict=True)):
        row = 253 + 42 * index
        rule(c, edge, 907, row - 19)
        text(c, edge, row + 6, month, size=16)
        for method_name, right, color in (("full_frame", 725, RUST), ("locked", 899, FOREST)):
            value = f'{item[method_name]["outside_changed_by_at_least_24"]:,}'
            text(c, right - stringWidth(value, "Helvetica-Bold", 18), row + 6, value,
                 size=18, font="Helvetica-Bold", color=color)
    rule(c, edge, 907, 360)
    lines(c, edge, 386, ("The cutoff counts a move of at least 24 in any RGB channel,",
                        "on a 0–255 scale. It measures pixel drift."),
          leading=18, size=12.5, color=MUTED, max_width=451)
    text(c, 52, 465, "The result verifies the edit boundary. Larger runs and human ratings would test visual quality.",
         size=15, color=MUTED, max_width=860)
    footer(c, 6, "Source  /  Pixel comparison of the saved PNGs with the original frames")


def evaluation(c):
    page(c, "How the project checks likeness")
    text(c, 50, 120, "The original January photo has two saved generation passes.",
         size=18, color=MUTED)
    scores = json.loads((EVALUATION / "scores.json").read_text(encoding="utf-8"))
    panels = [("Maya’s reference", "crops/person_maya_face_0.png", "")]
    for label, step in zip(("First pass", "Final pass"), scores["scenes"][0]["passes"], strict=True):
        maya = next(candidate for candidate in step["candidates"] if candidate["person_id"] == "person_maya")
        crop = next(face["aligned_crop"] for face in step["faces"] if face["face_index"] == maya["face_index"])
        panels.append((label, crop, f'{maya["similarity"]:.3f}'))
    for index, (label, path, score) in enumerate(panels):
        x = 50 + index * 197
        image(c, EVALUATION / path, x, 160, 176, 176)
        text(c, x, 365, label, size=16, font="Helvetica-Bold")
        if score:
            text(c, x, 403, score, size=29, font="Helvetica-Bold", color=RUST)
    text(c, 648, 177, "Model comparison", size=20, font="Helvetica-Bold")
    lines(c, 648, 205, ("SCRFD locates faces. ArcFace scores",
                        "how closely each crop matches the",
                        "reference. Pose can move the score."),
          leading=20, size=14.5, color=MUTED, max_width=264)
    rule(c, 648, 907, 267)
    text(c, 648, 298, "Independent review", size=20, font="Helvetica-Bold")
    lines(c, 648, 326, ("Reviewers judge faces, objects and",
                        "the scene with model scores hidden."),
          leading=20, size=14.5, color=MUTED, max_width=264)
    text(c, 50, 465, "ArcFace scores are cosine similarities. The new repairs were checked separately for pixel drift.",
         size=15, color=MUTED, max_width=860)
    footer(c, 7, "Sources  /  Saved January ArcFace scores and the demo site’s human rating guide")


def live_demo(c):
    page(c, "Live demo")
    image(c, HERE / "repair-demo.jpg", 50, 113, 553, 347)
    outline(c, 50, 113, 553, 347, color=RULE, dashed=False)
    c.linkURL(URL, (50, H - 460, 603, H - 113), relative=0, thickness=0)
    text(c, 635, 145, "Open October", size=22, font="Helvetica-Bold")
    lines(c, 635, 176, ("Pull the slider left to reveal the", "mug on the windowsill."),
          leading=22, size=16, color=MUTED, max_width=275)
    rule(c, 635, 909, 224)
    text(c, 635, 259, "Switch to full-frame", size=22, font="Helvetica-Bold")
    lines(c, 635, 290, ("Turn on Highlight changes.", "Look at the glass by Jonah."),
          leading=22, size=16, color=MUTED, max_width=275)
    text(c, 635, 381, "Run from the repository root", size=13, font="Helvetica-Bold")
    text(c, 635, 404, "uv run python demo_site/server.py", size=12, font="Courier", max_width=274)
    text(c, 635, 434, "Open the comparison", size=13, color=RUST)
    c.linkURL(URL, (635, H - 440, 775, H - 418), relative=0, thickness=0)
    footer(c, 8, "Saved images load locally. The demo needs no API key.")


def main():
    cases = json.loads((STUDY / "evidence.json").read_text(encoding="utf-8"))["cases"]
    january, _, october = cases
    rl_config.useA85 = 0
    pdf = canvas.Canvas(str(HERE / "ai-camera-roll-demo.pdf"), pagesize=(W, H), pageCompression=1, invariant=1)
    pdf.setTitle("AI Camera Roll")
    pdf.setAuthor("Ethan Wei, Alistair King, Tanay Tandon")
    cover(pdf)
    album(pdf)
    full_frame(pdf, october)
    method(pdf, january)
    details(pdf, cases)
    results(pdf, cases)
    evaluation(pdf)
    live_demo(pdf)
    pdf.save()


if __name__ == "__main__":
    main()
