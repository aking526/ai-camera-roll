"""Repair a region of any saved photo while preserving all pixels outside it."""

import argparse
import json
from pathlib import Path

from PIL import Image

from ai_camera_roll.openrouter_images import OpenRouterImageModel
from ai_camera_roll.repair import RepairRegion, encode_png, measure_change, read_rgb, repair_photo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path, help="New PNG file.")
    parser.add_argument("--box", nargs=4, type=int, required=True, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    parser.add_argument("--feather", type=int, default=12)
    parser.add_argument("--protect-mask", type=Path, help="Source-sized grayscale image. White preserves the original.")
    parser.add_argument("--align-crop", action="store_true",
                        help="Estimate a shift of up to four pixels from the background around the edit.")
    parser.add_argument("--prompt", required=True, help="Describe the target in the context crop.")
    parser.add_argument("--reference", type=Path, action="append", default=[])
    args = parser.parse_args()
    if args.output.suffix.lower() != ".png" or args.output.exists():
        parser.error("Choose a new .png output.")
    source = read_rgb(args.source.read_bytes())
    protection = None
    if args.protect_mask:
        with Image.open(args.protect_mask) as mask:
            protection = mask.convert("L")
    region = RepairRegion(tuple(args.box), args.feather, protection)
    region.validate(source.size)
    result = repair_photo(
        source, region=region, prompt=args.prompt, image_model=OpenRouterImageModel(),
        references=tuple(path.read_bytes() for path in args.reference), align_crop=args.align_crop,
    )
    with args.output.open("xb") as output:
        output.write(encode_png(result.image))
    print(json.dumps({"region": region.box, "sampling_offset": result.offset, **measure_change(source, result.image, region)}))


if __name__ == "__main__":
    main()
