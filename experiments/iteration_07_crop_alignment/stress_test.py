"""Post-primary diagnostic: recover known three-pixel shifts of saved repair candidates.

The eight nonzero integer translations and the zero control are repeated technical
challenges on each of the original three candidates. Positive dx moves the candidate
content to the right; the correct sampling offset is then also positive dx.
"""

import argparse
from hashlib import sha256
from itertools import product
import json

from PIL import Image, ImageChops

from ai_camera_roll.repair import RepairRegion, composite_candidate, estimate_candidate_offset, measure_change, read_rgb
from run import HAND, HERE, ROOT, STUDY, rgb_mae, verified_bytes


def shift_x(image, displacement):
    if displacement == 0:
        return image
    width, height = image.size
    column = 0 if displacement > 0 else width - 1
    fill_start = 0 if displacement > 0 else width + displacement
    fill = image.crop((column, 0, column + 1, height)).resize(
        (abs(displacement), height), Image.Resampling.NEAREST
    )
    shifted = image.copy()
    shifted.paste(image, (displacement, 0))
    shifted.paste(fill, (fill_start, 0))
    return shifted


def translate(image, dx, dy):
    """Replicate the nearest edge pixel in any newly exposed location."""
    horizontal = shift_x(image, dx)
    if dy == 0:
        return horizontal
    return shift_x(horizontal.transpose(Image.Transpose.TRANSPOSE), dy).transpose(Image.Transpose.TRANSPOSE)


def measure(reference, changed, region, source):
    difference = ImageChops.difference(reference, changed)
    outside = measure_change(source, changed, region)["outside_changed"]
    if outside:
        raise ValueError("A stress-test output changed source pixels outside the repair box.")
    return {
        "inside_box_rgb_mae": rgb_mae(difference.crop(region.box), None),
        "exact_whole_image_match": difference.getbbox() is None,
        "outside_changed_vs_source": outside,
    }


def challenge(case, original):
    name = case["id"]
    inputs = original["input_file_sha256"]
    source = read_rgb(verified_bytes(ROOT / "output/images/photos" / case["source"], inputs["source"]))
    candidate = read_rgb(verified_bytes(STUDY / name / "local-candidate.png", inputs["candidate"]))
    protection = None
    reference_path = STUDY / name / "locked.png"
    if name == "january":
        verified_bytes(HAND / "protection-mask.png", inputs["protection_mask"])
        with Image.open(HAND / "protection-mask.png") as saved_mask:
            protection = saved_mask.copy()
        reference_path = HAND / "finger-protected.png"
    reference = read_rgb(verified_bytes(reference_path, inputs["baseline"]))
    region = RepairRegion(tuple(case["box"]), case["feather"], protection)
    x, y, right, bottom = region.context_box(source.size)
    fitted = candidate.resize((right - x, bottom - y), Image.Resampling.LANCZOS)
    results = []
    for dx, dy in [(0, 0)] + [p for p in product((-3, 0, 3), repeat=2) if p != (0, 0)]:
        injected = translate(fitted, dx, dy)
        direct = composite_candidate(source, candidate=injected, region=region)
        offset = estimate_candidate_offset(source, candidate=injected, region=region)
        aligned = composite_candidate(source, candidate=injected, region=region, offset=offset)
        direct_scores = measure(reference, direct, region, source)
        aligned_scores = measure(reference, aligned, region, source)
        if (dx, dy) == (0, 0):
            if not direct_scores["exact_whole_image_match"] or not aligned_scores["exact_whole_image_match"]:
                raise ValueError(f"{name}: zero-injection control differs from primary archived result.")
            if list(offset) != original["offset_sample_xy"]:
                raise ValueError(f"{name}: zero-injection offset differs from original estimate.")
        results.append({
            "injected_content_xy": [dx, dy],
            "estimated_sample_xy": list(offset),
            "baseline": direct_scores,
            "aligned": aligned_scores,
        })
    return {"input_file_sha256": inputs, "trials": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Replay each injection and verify saved measurements.")
    args = parser.parse_args()
    primary_bytes = (HERE / "results.json").read_bytes()
    primary = json.loads(primary_bytes)
    evidence = verified_bytes(STUDY / "evidence.json", primary["region_evidence_file_sha256"])
    report = {
        "study": "Post-primary positive control with known synthetic translations",
        "model_calls": 0,
        "primary_results_file_sha256": sha256(primary_bytes).hexdigest(),
        "reference": "Original preserved control, with the January hand mask retained",
        "units": "Source-pixel integer shift, with nearest-edge replication",
        "cases": {case["id"]: challenge(case, primary["cases"][case["id"]]) for case in json.loads(evidence)["cases"]},
    }
    path = HERE / "stress-results.json"
    if args.check:
        if json.loads(path.read_text()) != report:
            raise ValueError("Recomputed synthetic challenge results differ from the saved measurements.")
    else:
        path.write_text(json.dumps(report, indent=2) + "\n")
    for scene, records in report["cases"].items():
        trials = [r for r in records["trials"] if r["injected_content_xy"] != [0, 0]]
        found = sum(r["estimated_sample_xy"] == r["injected_content_xy"] for r in trials)
        matched = sum(r["aligned"]["exact_whole_image_match"] for r in trials)
        print(f"{scene}: {found}/{len(trials)} injected offsets recovered, {matched}/{len(trials)} exact repairs.")


if __name__ == "__main__":
    main()
