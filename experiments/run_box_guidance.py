"""Run a bounded, paired face-box guidance experiment on the saved pilot.

Preparation is local. --run makes up to four image generation calls, skips
completed calls, and stops after a failed call. It never retries a failure.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path

from PIL import Image, ImageDraw
import yaml

from ai_camera_roll.images import CloudflareImageModel, png_bytes

ROOT = Path(__file__).resolve().parents[1]
PRIOR = ROOT / "experiments/iteration_01_portrait_retention_2026-11-04"
OUT = ROOT / "experiments/iteration_02_box_guidance_2026-11-19"
MONTHS = {0: "january", 1: "february", 3: "august", 4: "october"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "inputs").mkdir(exist_ok=True)
    (OUT / "images").mkdir(exist_ok=True)
    manifest = yaml.safe_load((PRIOR / "records/portrait_reference_generation_manifest.yaml").read_text())
    scores = json.loads((PRIOR / "results/raw/faces_control.json").read_text())
    old_requests = json.loads((PRIOR / "records/image_requests.json").read_text())
    experiments = []
    for index, month in MONTHS.items():
        step = manifest["photos"][index]["passes"][1]
        face = scores["scenes"][index]["passes"][0]["faces"][0]
        source = PRIOR / f"images/control/{month}_pass_1.png"
        image = Image.open(source).convert("RGB")
        assert image.size == (1024, 1024)
        box = [round(v) for v in face["bbox"]]
        # Add context around the detected face; same rule for all four images.
        pad = round(max(box[2] - box[0], box[3] - box[1]) * .15)
        box = [max(0, box[0] - pad), max(0, box[1] - pad),
               min(image.width - 1, box[2] + pad), min(image.height - 1, box[3] + pad)]
        ImageDraw.Draw(image).rectangle(box, outline=(255, 0, 0), width=8)
        marked = OUT / f"inputs/{month}_box.png"
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        marked_bytes = buffer.getvalue()
        if marked.exists() and marked.read_bytes() != marked_bytes:
            raise ValueError(f"Existing marked input differs: {month}")
        if not marked.exists():
            marked.write_bytes(marked_bytes)
        inputs = [marked]
        for item in step["inputs"][1:]:
            inputs.append(PRIOR / f"images/references/{item['entity_id']}_conditioning.png")
        control = next(r for r in old_requests if r["condition"] == "portrait_reference" and r["seed"] == step["seed"])
        if digest(step["prompt"].encode()) != control["prompt_sha256"]:
            raise ValueError(f"Saved control prompt differs: {month}")
        unmarked = [source, *inputs[1:]]
        if [digest(png_bytes(p.read_bytes(), reference=True)) for p in unmarked] != control["input_sha256"]:
            raise ValueError(f"Saved control inputs differ: {month}")
        appendix = (" In image 0, the person whose face is surrounded by the red rectangle is Maya. "
                    "Apply the Maya portrait reference only to that person, keep the others' faces unchanged, "
                    "and remove the red rectangle completely from the finished photograph.")
        experiments.append({
            "photo_index": index, "month": month, "seed": step["seed"],
            "face_index_in_shared_first_pass": 0, "detector_bbox": face["bbox"], "drawn_bbox": box,
            "shared_first_pass": str(source.relative_to(ROOT)), "shared_first_pass_sha256": digest(source.read_bytes()),
            "inputs": [str(p.relative_to(ROOT)) for p in inputs],
            "input_sha256": [digest(p.read_bytes()) for p in inputs],
            "provider_input_sha256": [digest(png_bytes(p.read_bytes(), reference=True)) for p in inputs],
            "prompt": step["prompt"] + appendix,
            "output": str((OUT / f"images/{month}_pass_2.png").relative_to(ROOT)),
        })
    plan = {"hypothesis": "A box around the existing protagonist reduces wrong-person edits.",
            "method": "Add a red box to shared scene and a box-specific prompt appendix; portrait and other references unchanged.",
            "model": "@cf/black-forest-labs/flux-2-klein-4b", "input_preprocessing": "448px white padded reference inputs",
            "maximum_calls": 4, "target_selection": "Detector index 0, visually verified by experimenter before treatment.",
            "controls": "Saved portrait_reference outputs use same first pass, other references, prompt and seed, without box or appendix.",
            "provider_determinism": "Same seed is not a guarantee of provider reproducibility; controls are prior saved calls.",
            "experiments": experiments}
    path = OUT / "plan.json"
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError("Plan changed; choose a new experiment directory")
    write_json(path, plan)
    print(f"Prepared {len(experiments)} marked inputs and frozen plan at {OUT}", flush=True)


def run():
    plan = json.loads((OUT / "plan.json").read_text())
    ledger_path = OUT / "requests.json"
    ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else []
    if any(e["status"] != "completed" for e in ledger):
        raise RuntimeError("A previous call failed or was interrupted; inspect it before any retry.")
    if len(ledger) > plan["maximum_calls"]:
        raise ValueError("Ledger exceeds request budget")
    model = CloudflareImageModel(model=plan["model"])
    for case in plan["experiments"]:
        if any(e["month"] == case["month"] for e in ledger):
            entry = next(e for e in ledger if e["month"] == case["month"])
            if digest((ROOT / case["output"]).read_bytes()) != entry["output_sha256"]:
                raise ValueError("Saved output changed")
            continue
        paths = [ROOT / p for p in case["inputs"]]
        if [digest(p.read_bytes()) for p in paths] != case["input_sha256"]:
            raise ValueError("Input changed after preparation")
        if len(ledger) >= plan["maximum_calls"]:
            raise ValueError("Request budget reached")
        entry = {"month": case["month"], "status": "attempted"}
        ledger.append(entry)
        write_json(ledger_path, ledger)
        print(f"Generating {case['month']} ({len(ledger)}/{plan['maximum_calls']})", flush=True)
        try:
            output = model.generate(case["prompt"], references=[p.read_bytes() for p in paths], seed=case["seed"])
            (ROOT / case["output"]).write_bytes(output)
            entry.update(status="completed", output_sha256=digest(output))
        except Exception as error:
            # Do not write provider responses or credentials into shared records.
            entry.update(status="failed", error_type=type(error).__name__,
                         http_status=getattr(getattr(error, "response", None), "status_code", None))
            write_json(ledger_path, ledger)
            raise RuntimeError(f"Generation failed for {case['month']}: {entry}") from None
        write_json(ledger_path, ledger)
    print("All planned calls completed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Make at most four image-generation calls")
    args = parser.parse_args()
    prepare()
    if args.run:
        run()
