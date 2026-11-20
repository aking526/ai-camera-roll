"""Test text-only target guidance on four saved scene edits; --run makes four calls."""

import argparse
import hashlib
import json
from pathlib import Path

import yaml
from ai_camera_roll.images import CloudflareImageModel, png_bytes

ROOT = Path(__file__).resolve().parents[1]
PRIOR = ROOT / "experiments/iteration_01_portrait_retention_2026-11-04"
OUT = ROOT / "experiments/iteration_03_role_guidance_2026-11-19"
CASES = {
    0: ("january", "the person on the left wearing a green cap, glasses and gray hoodie"),
    1: ("february", "the person on the left with glasses and a gray sweater, holding the serving spoon"),
    3: ("august", "the person on the left wearing the green cap and seated on the blanket"),
    4: ("october", "the person on the left at the stove wearing a braid and apron"),
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "images").mkdir(exist_ok=True)
    manifest = yaml.safe_load((PRIOR / "records/portrait_reference_generation_manifest.yaml").read_text())
    old_requests = json.loads((PRIOR / "records/image_requests.json").read_text())
    cases = []
    for index, (month, location) in CASES.items():
        step = manifest["photos"][index]["passes"][1]
        inputs = [PRIOR / f"images/control/{month}_pass_1.png"]
        inputs += [PRIOR / f"images/references/{item['entity_id']}_conditioning.png"
                   for item in step["inputs"][1:]]
        control = next(r for r in old_requests if r["condition"] == "portrait_reference" and r["seed"] == step["seed"])
        if digest(step["prompt"].encode()) != control["prompt_sha256"]:
            raise ValueError(f"Saved control prompt differs: {month}")
        if [digest(png_bytes(p.read_bytes(), reference=True)) for p in inputs] != control["input_sha256"]:
            raise ValueError(f"Saved control inputs differ: {month}")
        appendix = (f" In image 0, {location} is Maya. Apply the Maya portrait reference only to that "
                    "person and keep the others' faces unchanged.")
        cases.append({"photo_index": index, "month": month, "seed": step["seed"],
                      "target_description": location, "prompt": step["prompt"] + appendix,
                      "inputs": [str(p.relative_to(ROOT)) for p in inputs],
                      "input_sha256": [digest(p.read_bytes()) for p in inputs],
                      "provider_input_sha256": [digest(png_bytes(p.read_bytes(), reference=True)) for p in inputs],
                      "output": str((OUT / f"images/{month}_pass_2.png").relative_to(ROOT))})
    plan = {"hypothesis": "Explicit position and appearance identify the intended person without marker artifacts.",
            "model": "@cf/black-forest-labs/flux-2-klein-4b", "maximum_calls": 4,
            "controls": "Existing portrait-reference results share scene, references, base prompt and seed.",
            "change": "Append a manually specified position and appearance description and preservation instruction.",
            "provider_determinism": "Same seed does not guarantee reproduction of saved control calls.", "experiments": cases}
    path = OUT / "plan.json"
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError("Plan changed; use a new experiment directory")
    write_json(path, plan)
    print(f"Prepared {len(cases)} cases at {OUT}", flush=True)


def run():
    plan = json.loads((OUT / "plan.json").read_text())
    ledger_path = OUT / "requests.json"
    ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else []
    if any(e["status"] != "completed" for e in ledger):
        raise RuntimeError("Previous call failed or was interrupted; inspect before retry")
    model = CloudflareImageModel(model=plan["model"])
    for case in plan["experiments"]:
        if any(e["month"] == case["month"] for e in ledger):
            entry = next(e for e in ledger if e["month"] == case["month"])
            if digest((ROOT / case["output"]).read_bytes()) != entry["output_sha256"]:
                raise ValueError("Saved output changed")
            continue
        inputs = [ROOT / path for path in case["inputs"]]
        if [digest(p.read_bytes()) for p in inputs] != case["input_sha256"]:
            raise ValueError("Input changed after plan preparation")
        if len(ledger) >= plan["maximum_calls"]:
            raise ValueError("Request budget reached")
        entry = {"month": case["month"], "status": "attempted"}
        ledger.append(entry)
        write_json(ledger_path, ledger)
        print(f"Generating {case['month']} ({len(ledger)}/{plan['maximum_calls']})", flush=True)
        try:
            result = model.generate(case["prompt"], references=[p.read_bytes() for p in inputs], seed=case["seed"])
            (ROOT / case["output"]).write_bytes(result)
            entry.update(status="completed", output_sha256=digest(result))
        except Exception as error:
            entry.update(status="failed", error_type=type(error).__name__,
                         http_status=getattr(getattr(error, "response", None), "status_code", None))
            write_json(ledger_path, ledger)
            raise RuntimeError(f"Generation failed for {case['month']}: {entry}") from None
        write_json(ledger_path, ledger)
    print("All planned calls completed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    prepare()
    if args.run:
        run()
