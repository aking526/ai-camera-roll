"""Render one full-frame edit and one region-locked edit per saved case."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from hashlib import sha256

from PIL import Image

from ai_camera_roll.openrouter_images import OpenRouterImageModel
from ai_camera_roll.repair import (
    RepairRegion, composite_candidate, encode_png, measure_change, read_rgb, repair_photo,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
IMAGE_ROOT = ROOT / "output/images"
DEMO_ROOT = ROOT / "demo_site/dist"
PREFIX = "Edit the first supplied photograph. Keep its exact camera view, framing, light, and geometry. "
LOCAL_CONTEXT = "The first image is a context crop. Keep the crop boundaries and scale fixed. "


def run_case(case: dict, root: Path, model: OpenRouterImageModel | None) -> dict:
    key = case["id"]
    target = root / key
    if model is not None:
        target.mkdir(exist_ok=True)
    source_bytes = (IMAGE_ROOT / "photos" / case["source"]).read_bytes()
    reference = (IMAGE_ROOT / "references/objects" / case["reference"]).read_bytes()
    source = read_rgb(source_bytes)
    region = RepairRegion(tuple(case["box"]), case["feather"])
    global_prompt = PREFIX + case["instruction"]
    local_prompt = PREFIX + LOCAL_CONTEXT + case["instruction"]
    local_path = target / "locked.png"
    global_path = target / "full-frame.png"
    candidate_path = target / "local-candidate.png"
    if model is not None and not (local_path.exists() and candidate_path.exists()):
        print(f"{key}: generating local crop", flush=True)
        repair = repair_photo(source, region=region, prompt=local_prompt, image_model=model, references=(reference,))
        candidate_path.write_bytes(encode_png(repair.candidate))
        local_path.write_bytes(encode_png(repair.image))
    if model is not None and not global_path.exists():
        print(f"{key}: generating full-frame control", flush=True)
        raw = read_rgb(model.generate(global_prompt, references=(source_bytes, reference)))
        if raw.width != raw.height or source.width != source.height:
            raise ValueError("The study expects a square control and source.")
        global_path.write_bytes(encode_png(raw.resize(source.size, Image.Resampling.LANCZOS)))
    saved_edit = read_rgb(local_path.read_bytes())
    replay = composite_candidate(source, candidate=read_rgb(candidate_path.read_bytes()), region=region)
    if saved_edit.tobytes() != replay.tobytes():
        raise ValueError(f"{key}: saved repair does not match the candidate replay.")
    locked = measure_change(source, saved_edit, region)
    control = measure_change(source, read_rgb(global_path.read_bytes()), region)
    if locked["outside_changed"]:
        raise ValueError(f"{key}: edited pixels escaped the repair box.")
    if not locked["inside_changed"]:
        raise ValueError(f"{key}: the candidate made no changes in the repair box.")
    return {
        **case,
        "full_frame_prompt": global_prompt,
        "local_prompt": local_prompt,
        "context_box": region.context_box(source.size),
        "size": source.size,
        "sha256": {
            "source": sha256(source_bytes).hexdigest(),
            "reference": sha256(reference).hexdigest(),
            **{path.stem: sha256(path.read_bytes()).hexdigest()
               for path in (local_path, global_path, candidate_path)},
        },
        "locked": locked,
        "full_frame": control,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEMO_ROOT / "repair-study")
    parser.add_argument("--measure-only", action="store_true", help="Use saved images only. Compute the manifest if it is missing.")
    parser.add_argument("--check", action="store_true", help="Require a recorded manifest and verify it without changing any files.")
    args = parser.parse_args()
    cases = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))
    evidence_path = args.output / "evidence.json"
    archived = evidence_path.is_file()
    if args.check and not archived:
        parser.error(f"No recorded evidence found at {evidence_path}.")
    model = None
    if not args.measure_only and not archived:
        args.output.mkdir(parents=True, exist_ok=True)
        model = OpenRouterImageModel()
    with ThreadPoolExecutor(max_workers=len(cases)) as pool:
        tasks = [pool.submit(run_case, case, args.output, model) for case in cases]
        results = [task.result() for task in tasks]
    data = {"model": OpenRouterImageModel.model, "cases": results}
    manifest = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    if archived:
        if json.loads(evidence_path.read_text(encoding="utf-8")) != json.loads(manifest):
            raise ValueError("Replay differs from the recorded experiment. Check the inputs, prompts, hashes, and pixel counts.")
    else:
        evidence_path.write_text(manifest, encoding="utf-8")
    print(json.dumps([{"id": case["id"], "locked": case["locked"], "full_frame": case["full_frame"]} for case in results]))


if __name__ == "__main__":
    main()
