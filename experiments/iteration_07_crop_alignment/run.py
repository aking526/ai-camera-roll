"""Compare direct placement and background alignment of three saved repair candidates."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageChops

from ai_camera_roll.repair import (
    RepairRegion, composite_candidate, encode_png, estimate_candidate_offset, measure_change, read_rgb,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STUDY = ROOT / "demo_site/dist/repair-study"
HAND = ROOT / "experiments/iteration_06_finger_protection"
BORDER = 4


def verified_bytes(path, expected_digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected_digest:
        raise ValueError(f"Input differs from the original experiment: {path}")
    return data


def evaluation_masks(size, box, segments):
    left, top, right, bottom = box
    border = Image.new("L", size)
    border.paste(255, box)
    border.paste(0, (left + BORDER, top + BORDER, right - BORDER, bottom - BORDER))

    if len(segments) != 2:
        raise ValueError("Each scene requires two held-out segments.")
    selected = Image.new("L", size)
    used_sides = set()
    for x0, y0, x1, y1 in segments:
        inside = left <= x0 < x1 <= right and top <= y0 < y1 <= bottom
        width, height = x1 - x0, y1 - y0
        if (width, height) == (36, BORDER) and (y0 == top or y1 == bottom):
            side = "top" if y0 == top else "bottom"
        elif (width, height) == (BORDER, 36) and (x0 == left or x1 == right):
            side = "left" if x0 == left else "right"
        else:
            raise ValueError("Each segment must be a 36 by 4 strip on an inside edge.")
        segment = (x0, y0, x1, y1)
        if not inside or side in used_sides or selected.crop(segment).getbbox():
            raise ValueError(f"Invalid, overlapping or same-side edge strip: {segment}")
        used_sides.add(side)
        selected.paste(255, segment)
    return selected, border


def rgb_mae(difference, mask):
    histogram = difference.histogram(mask=mask)
    channel_samples = sum(histogram)
    total = sum((index % 256) * count for index, count in enumerate(histogram))
    return {
        "pixels": channel_samples // 3,
        "channel_samples": channel_samples,
        "sum_absolute_error": total,
        "mean": total / channel_samples,
    }


def score(source, image, region, selected, border):
    difference = ImageChops.difference(source, image)
    spatial = measure_change(source, image, region)
    result = {
        "heldout_rgb_mae": rgb_mae(difference, selected),
        "border_rgb_mae": rgb_mae(difference, border),
        "outside_pixels": spatial["outside_pixels"],
        "outside_changed_any": spatial["outside_changed"],
    }
    if result["outside_changed_any"]:
        raise ValueError("Replay changed pixels outside the repair rectangle.")
    if region.protection_mask is not None:
        solid = region.protection_mask.crop(region.box).point(lambda v: 255 if v == 255 else 0)
        r, g, b = difference.crop(region.box).split()
        max_channel = ImageChops.lighter(ImageChops.lighter(r, g), b)
        hist = max_channel.histogram(mask=solid)
        result["protected_interior_pixels"] = sum(hist)
        result["protected_interior_changed_any"] = sum(hist[1:])
        if result["protected_interior_changed_any"]:
            raise ValueError("Replay changed fully protected January hand pixels.")
    result["output_rgb_sha256"] = sha256(image.tobytes()).hexdigest()
    return result


def replay(case, hand, segments):
    name = case["id"]
    old_hash = case["sha256"]
    source = read_rgb(verified_bytes(ROOT / "output/images/photos" / case["source"], old_hash["source"]))
    candidate = read_rgb(verified_bytes(STUDY / name / "local-candidate.png", old_hash["local-candidate"]))
    archived_path = STUDY / name / "locked.png"
    baseline_digest = old_hash["locked"]
    inputs = {"source": old_hash["source"], "candidate": old_hash["local-candidate"]}
    mask = None
    if name == "january":
        hand_hash = hand["sha256"]
        if any(hand_hash[key] != old_hash[key] for key in ("source", "local-candidate", "locked")):
            raise ValueError("The January reference studies disagree about the saved inputs.")
        if hand["box"] != case["box"] or hand["feather"] != case["feather"]:
            raise ValueError("The January reference studies disagree about the repair region.")
        mask_path = HAND / "protection-mask.png"
        verified_bytes(mask_path, hand_hash["protection-mask"])
        with Image.open(mask_path) as original_mask:
            mask = original_mask.copy()
        inputs["protection_mask"] = hand_hash["protection-mask"]
        archived_path = HAND / "finger-protected.png"
        baseline_digest = hand_hash["finger-protected"]
    inputs["baseline"] = baseline_digest
    archived = read_rgb(verified_bytes(archived_path, baseline_digest))
    region = RepairRegion(tuple(case["box"]), case["feather"], mask)
    direct = composite_candidate(source, candidate=candidate, region=region)
    if direct.size != archived.size or direct.tobytes() != archived.tobytes():
        raise ValueError(f"{name}: the unshifted control did not reproduce the archived repair.")
    selected, border = evaluation_masks(source.size, region.box, segments)
    offset = estimate_candidate_offset(source, candidate=candidate, region=region)
    aligned = composite_candidate(source, candidate=candidate, region=region, offset=offset)
    result = {
        "input_file_sha256": inputs,
        "repair_box_xyxy": list(region.box),
        "feather_pixels": region.feather,
        "offset_sample_xy": list(offset),
        "heldout_segments_xyxy": segments,
        "baseline": score(source, direct, region, selected, border),
        "aligned": score(source, aligned, region, selected, border),
    }
    return result, aligned


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Recompute and verify the saved RGB pixels and scores.")
    args = parser.parse_args()
    band_bytes = (HERE / "bands.json").read_bytes()
    bands = json.loads(band_bytes)
    region_bytes = (STUDY / "evidence.json").read_bytes()
    hand_bytes = (HAND / "results.json").read_bytes()
    cases = json.loads(region_bytes)["cases"]
    names = [case["id"] for case in cases]
    if set(names) != {"january", "may", "october"} or len(names) != 3 or set(bands) != set(names):
        raise ValueError("The protocol and archived evidence must cover the same three scenes.")
    results = {
        "model_calls": 0,
        "protocol_file_sha256": sha256((HERE / "protocol.md").read_bytes()).hexdigest(),
        "bands_file_sha256": sha256(band_bytes).hexdigest(),
        "region_evidence_file_sha256": sha256(region_bytes).hexdigest(),
        "hand_evidence_file_sha256": sha256(hand_bytes).hexdigest(),
        "cases": {},
    }
    hand = json.loads(hand_bytes)
    rendered = {}
    for case in cases:
        name = case["id"]
        record, image = replay(case, hand, bands[name])
        results["cases"][name] = record
        rendered[name] = image
    if args.check:
        if results != json.loads((HERE / "results.json").read_text()):
            raise ValueError("The replay differs from the saved scores or evidence hashes.")
        for name, image in rendered.items():
            saved = read_rgb((HERE / f"{name}-aligned.png").read_bytes())
            if saved.size != image.size or saved.tobytes() != image.tobytes():
                raise ValueError(f"{name}: saved aligned PNG differs from the replay.")
    else:
        with TemporaryDirectory(dir=HERE) as dirname:
            staging = Path(dirname)
            for name, image in rendered.items():
                (staging / f"{name}-aligned.png").write_bytes(encode_png(image))
            (staging / "results.json").write_text(json.dumps(results, indent=2) + "\n")
            for name in names:
                (staging / f"{name}-aligned.png").replace(HERE / f"{name}-aligned.png")
            (staging / "results.json").replace(HERE / "results.json")
    for name, record in results["cases"].items():
        before = record["baseline"]["heldout_rgb_mae"]["mean"]
        after = record["aligned"]["heldout_rgb_mae"]["mean"]
        print(f"{name}: sample offset {record['offset_sample_xy']}, held-out RGB MAE {before:.6f} -> {after:.6f}")


if __name__ == "__main__":
    main()
