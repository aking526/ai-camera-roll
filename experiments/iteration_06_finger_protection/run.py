"""Replay the January book repair with the original hands protected. No model calls."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from PIL import Image, ImageChops

from ai_camera_roll.repair import RepairRegion, composite_candidate, encode_png, measure_change, read_rgb

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STUDY = ROOT / "demo_site/dist/repair-study"
FINGER_CHECK = (380, 710, 400, 730)  # Fixed during the review of iteration 05.
DRAWING = (320, 830, 440, 900)  # Interior of the book, below the fingers.
THRESHOLD = 24


def difference(first, second):
    red, green, blue = ImageChops.difference(first, second).split()
    return ImageChops.lighter(ImageChops.lighter(red, green), blue)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify the saved PNG and scores without overwriting them.")
    args = parser.parse_args()
    evidence = json.loads((STUDY / "evidence.json").read_text())
    case = next(c for c in evidence["cases"] if c["id"] == "january")
    paths = {
        "source": ROOT / "output/images/photos" / case["source"],
        "local-candidate": STUDY / "january/local-candidate.png",
        "locked": STUDY / "january/locked.png",
    }
    inputs = {key: path.read_bytes() for key, path in paths.items()}
    hashes = {key: sha256(content).hexdigest() for key, content in inputs.items()}
    if any(case["sha256"][key] != digest for key, digest in hashes.items()):
        raise ValueError("A January input differs from the iteration 05 evidence.")
    source, candidate, baseline = (read_rgb(inputs[key]) for key in ("source", "local-candidate", "locked"))
    region = RepairRegion(tuple(case["box"]), case["feather"])
    replay = composite_candidate(source, candidate=candidate, region=region)
    if ImageChops.difference(replay, baseline).getbbox() is not None:
        raise ValueError("The original rectangular repair could not be reproduced.")

    mask_path = HERE / "protection-mask.png"
    with Image.open(mask_path) as mask_file:
        mask = mask_file.copy()
    protected = composite_candidate(source, candidate=candidate,
                                    region=RepairRegion(region.box, region.feather, mask))
    image_path = HERE / "finger-protected.png"
    if args.check:
        image_bytes = image_path.read_bytes()
        saved = read_rgb(image_bytes)
        if saved.size != protected.size or saved.tobytes() != protected.tobytes():
            raise ValueError("Saved protected image differs from the offline replay.")
    else:
        image_bytes = encode_png(protected)
    box_mask = Image.new("L", source.size)
    box_mask.paste(255, region.box)
    hard_mask = ImageChops.multiply(box_mask, mask.point(lambda v: 255 if v == 255 else 0))
    blended_edge = ImageChops.multiply(box_mask, mask.point(lambda v: 255 if 0 < v < 255 else 0))
    if hard_mask.crop(FINGER_CHECK).getextrema() != (255, 255) or mask.crop(DRAWING).getbbox():
        raise ValueError("Evaluation regions do not match the traced hands and book interior.")

    scores = {}
    for name, image in (("rectangle", baseline), ("finger_protected", protected)):
        change = difference(source, image)
        hand = change.histogram(mask=hard_mask)
        edge = change.histogram(mask=blended_edge)
        drawing = change.crop(DRAWING).histogram()
        scores[name] = {
            "hand_pixels": sum(hand), "hand_changed_any": sum(hand[1:]),
            "hand_changed_24": sum(hand[THRESHOLD:]),
            "blended_edge_pixels": sum(edge), "blended_edge_changed_24": sum(edge[THRESHOLD:]),
            "fixed_finger_patch_changed_24": sum(change.crop(FINGER_CHECK).histogram()[THRESHOLD:]),
            "drawing_pixels": sum(drawing), "drawing_changed_from_source_24": sum(drawing[THRESHOLD:]),
            "drawing_exact_match_to_previous_edit": difference(baseline, image).crop(DRAWING).histogram()[0],
            "outside_rectangle_changed_any": measure_change(source, image, region)["outside_changed"],
        }

    unmasked = mask.point(lambda value: 0 if value else 255)
    outside_mask = difference(baseline, protected).histogram(mask=unmasked)
    if sum(outside_mask[1:]):
        raise ValueError("The new compositor changed pixels outside the hand mask.")
    if scores["finger_protected"]["hand_changed_any"] or not scores["rectangle"]["drawing_changed_from_source_24"]:
        raise ValueError("Expected exact hand preservation and a visible change within the book.")
    result = {
        "case": "January sketchbook", "baseline_commit": "55459a2360d1e65b229ce4a1dbb5f616f510b9e3",
        "model_calls": 0, "box": region.box, "feather": region.feather, "channel_threshold": THRESHOLD,
        "fixed_finger_patch": FINGER_CHECK, "drawing_patch": DRAWING,
        "hand_region": "Fully white hand-mask pixels inside the original repair rectangle; antialiased border excluded.",
        "sha256": {**hashes, "protection-mask": sha256(mask_path.read_bytes()).hexdigest(),
                   "finger-protected": sha256(image_bytes).hexdigest()},
        "scores": scores,
    }
    result_path = HERE / "results.json"
    serialized = json.dumps(result, indent=2) + "\n"
    if args.check:
        if json.loads(result_path.read_text()) != json.loads(serialized):
            raise ValueError("Recorded January evidence differs from this replay.")
    else:
        image_path.write_bytes(image_bytes)
        result_path.write_text(serialized)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
