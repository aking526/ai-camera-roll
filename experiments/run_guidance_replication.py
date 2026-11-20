"""Repeat each saved portrait, box and role condition once with a new paired seed."""

import argparse
import hashlib
import json
from pathlib import Path

import yaml
from ai_camera_roll.images import CloudflareImageModel, png_bytes

ROOT = Path(__file__).resolve().parents[1]
PRIOR = ROOT / "experiments/iteration_01_portrait_retention_2026-11-04"
OUT = ROOT / "experiments/guidance_replication_2026-11-19"
BOX = ROOT / "experiments/iteration_02_box_guidance_2026-11-19"
ROLE = ROOT / "experiments/iteration_03_role_guidance_2026-11-19"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "images").mkdir(exist_ok=True)
    old = yaml.safe_load((PRIOR / "records/portrait_reference_generation_manifest.yaml").read_text())
    box = json.loads((BOX / "plan.json").read_text())["experiments"]
    role = json.loads((ROLE / "plan.json").read_text())["experiments"]
    cases = []
    for marked, described in zip(box, role, strict=True):
        if marked["month"] != described["month"] or marked["seed"] != described["seed"]:
            raise ValueError("Prior conditions disagree")
        index, month = marked["photo_index"], marked["month"]
        base = old["photos"][index]["passes"][1]
        seed = base["seed"] ^ 0x6D2B79F5
        for condition, case in (("portrait_reference", {"inputs": described["inputs"], "prompt": base["prompt"]}),
                                ("box_guidance", marked), ("role_guidance", described)):
            paths = [ROOT / name for name in case["inputs"]]
            cases.append({"month": month, "condition": condition, "seed": seed,
                          "prompt": case["prompt"], "inputs": case["inputs"],
                          "input_sha256": [digest(p.read_bytes()) for p in paths],
                          "provider_input_sha256": [digest(png_bytes(p.read_bytes(), reference=True)) for p in paths],
                          "output": str((OUT / f"images/{month}_{condition}.png").relative_to(ROOT))})
    plan = {"hypothesis": "Check whether the observed marker artifacts and identity tradeoffs persist with a second seed.",
            "model": "@cf/black-forest-labs/flux-2-klein-4b", "maximum_calls": 12,
            "design": "Four shared first passes, three edit conditions, one new seed per scene shared across conditions.",
            "caveats": "Not independent first passes or a new story; provider seed is not a guarantee of determinism.",
            "experiments": cases}
    path = OUT / "plan.json"
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError("Existing plan changed")
    write_json(path, plan)
    print(f"Prepared {len(cases)} paired calls in {OUT}", flush=True)


def run():
    plan = json.loads((OUT / "plan.json").read_text())
    ledger_path = OUT / "requests.json"
    ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else []
    if any(e["status"] != "completed" for e in ledger):
        raise RuntimeError("Earlier call failed or was interrupted; inspect before retry")
    model = CloudflareImageModel(model=plan["model"])
    for case in plan["experiments"]:
        existing = [r for r in ledger if r["month"] == case["month"] and r["condition"] == case["condition"]]
        if existing:
            if digest((ROOT / case["output"]).read_bytes()) != existing[0]["output_sha256"]:
                raise ValueError("Saved output changed")
            continue
        inputs = [ROOT / p for p in case["inputs"]]
        if [digest(p.read_bytes()) for p in inputs] != case["input_sha256"]:
            raise ValueError("Input changed since preparation")
        if len(ledger) >= plan["maximum_calls"]:
            raise ValueError("Request budget reached")
        entry = {"month": case["month"], "condition": case["condition"], "status": "attempted"}
        ledger.append(entry)
        write_json(ledger_path, ledger)
        print(f"Generating {case['month']} {case['condition']} ({len(ledger)}/12)", flush=True)
        try:
            result = model.generate(case["prompt"], references=[p.read_bytes() for p in inputs], seed=case["seed"])
            (ROOT / case["output"]).write_bytes(result)
            entry.update(status="completed", output_sha256=digest(result))
        except Exception as error:
            entry.update(status="failed", error_type=type(error).__name__,
                         http_status=getattr(getattr(error, "response", None), "status_code", None))
            write_json(ledger_path, ledger)
            raise RuntimeError(f"Generation failed: {entry}") from None
        write_json(ledger_path, ledger)
    print("All replication calls completed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    prepare()
    if args.run:
        run()
