"""Make report-ready comparison panels from saved guidance experiment images."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
PRIOR = ROOT / "experiments/iteration_01_portrait_retention_2026-11-04"
BOX = ROOT / "experiments/iteration_02_box_guidance_2026-11-19"
ROLE = ROOT / "experiments/iteration_03_role_guidance_2026-11-19"
REPEAT = ROOT / "experiments/guidance_replication_2026-11-19"
OUT = ROOT / "experiments/guidance_comparisons_2026-11-19/figures"


def font(size):
    for path in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def panel(month, repeat):
    sources = [("Shared first pass", PRIOR / f"images/control/{month}_pass_1.png")]
    if repeat:
        sources += [("Portrait reference", REPEAT / f"images/{month}_portrait_reference.png"),
                    ("Face box + portrait", REPEAT / f"images/{month}_box_guidance.png"),
                    ("Role text + portrait", REPEAT / f"images/{month}_role_guidance.png")]
    else:
        sources += [("Portrait reference", PRIOR / f"images/portrait_reference/{month}_pass_2.png"),
                    ("Face box + portrait", BOX / f"images/{month}_pass_2.png"),
                    ("Role text + portrait", ROLE / f"images/{month}_pass_2.png")]
    canvas = Image.new("RGB", (2048, 592), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((16, 10), f"{month.title()} — {'second seed' if repeat else 'first seed'}", font=font(24), fill="#17252d")
    for i, (label, path) in enumerate(sources):
        x = i * 512
        draw.text((x + 12, 49), label, font=font(19), fill="#17252d")
        im = Image.open(path).convert("RGB").resize((500, 500), Image.Resampling.LANCZOS)
        canvas.paste(im, (x + 6, 82))
    target = OUT / f"{month}_{'repeat' if repeat else 'initial'}.jpg"
    canvas.save(target, quality=92, subsampling=0)
    print(target.relative_to(ROOT))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for month in ("january", "february", "august", "october"):
        panel(month, False)
        panel(month, True)
