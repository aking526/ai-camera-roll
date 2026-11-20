"""Compare canonical-portrait and scene-anchor face assignment on saved edits.

Run `detect` first, inspect numbered detection overlays, then create the
role_labels.json file described in the accompanying experiment README. `score`
uses those independently specified role labels only for measuring assignment
agreement; neither matcher sees them for the final image.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/iteration_04_scene_anchor_evaluation_2026-11-19"
PRIOR = ROOT / "experiments/iteration_01_portrait_retention_2026-11-04"
BOX = ROOT / "experiments/iteration_02_box_guidance_2026-11-19"
ROLE = ROOT / "experiments/iteration_03_role_guidance_2026-11-19"
REPLICATION = ROOT / "experiments/guidance_replication_2026-11-19"
MONTHS = ("january", "february", "august", "october")
CONDITIONS = ("control", "portrait_reference", "box_guidance", "role_guidance",
              "portrait_reference_repeat", "box_guidance_repeat", "role_guidance_repeat")
PEOPLE = ("maya", "priya", "jonah")


def score_assignment(refs, faces, roles, truth):
    """One-to-one assignment plus agreement with separately supplied role labels."""
    refs = np.asarray(refs, dtype=float)
    faces = np.asarray(faces, dtype=float)
    if refs.ndim != 2 or faces.ndim != 2 or refs.shape[1] != faces.shape[1]:
        raise ValueError("Reference and face embeddings must be 2-D with equal feature dimensions")
    if len(roles) != len(refs) or len(set(roles)) != len(roles) or set(roles) != set(truth):
        raise ValueError("Roles and truth must identify every reference exactly once")
    matrix = refs @ faces.T
    matched = {roles[i]: int(j) for i, j in zip(*linear_sum_assignment(-matrix))}
    return {"cosine_matrix": matrix.tolist(), "assigned_face": matched,
            "role_agreement": {r: (None if truth[r] is None else matched.get(r) == truth[r]) for r in roles}}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_paths():
    data = {f"reference_{p}": PRIOR / f"images/references/person_{p}_original.png" for p in PEOPLE}
    for month in MONTHS:
        data[f"{month}_first"] = PRIOR / f"images/control/{month}_pass_1.png"
        data[f"{month}_control"] = PRIOR / f"images/control/{month}_pass_2.png"
        data[f"{month}_portrait_reference"] = PRIOR / f"images/portrait_reference/{month}_pass_2.png"
        data[f"{month}_box_guidance"] = BOX / f"images/{month}_pass_2.png"
        data[f"{month}_role_guidance"] = ROLE / f"images/{month}_pass_2.png"
        for condition in ("portrait_reference", "box_guidance", "role_guidance"):
            data[f"{month}_{condition}_repeat"] = REPLICATION / f"images/{month}_{condition}.png"
    return data


def detect():
    from insightface.app import FaceAnalysis
    from insightface.utils.face_align import norm_crop

    models = ROOT / "evaluation/model-cache/models/buffalo_l"
    provenance = json.loads((ROOT / "evaluation/model-provenance.json").read_text())
    for name, expected in provenance["extracted_models_sha256"].items():
        if digest(models / name) != expected:
            raise ValueError(f"Model checksum mismatch: {name}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "crops").mkdir(exist_ok=True)
    (OUT / "overlays").mkdir(exist_ok=True)
    app = FaceAnalysis(name=str(models), allowed_modules=["detection", "recognition"],
                       providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(640, 640), det_thresh=.5)
    results = {}
    for key, path in source_paths().items():
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Missing or unreadable image: {path}")
        faces = sorted(app.get(image), key=lambda f: float(f.bbox[0]))
        overlay = image.copy()
        records = []
        for i, face in enumerate(faces):
            box = np.round(face.bbox).astype(int)
            cv2.rectangle(overlay, tuple(box[:2]), tuple(box[2:]), (0, 255, 255), 3)
            cv2.putText(overlay, str(i), (int(box[0]), max(24, int(box[1]) - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 0, 255), 2)
            crop = OUT / "crops" / f"{key}_{i}.png"
            if not cv2.imwrite(str(crop), norm_crop(image, landmark=face.kps, image_size=112)):
                raise OSError(crop)
            records.append({"index": i, "bbox": face.bbox.tolist(), "confidence": float(face.det_score),
                            "crop": str(crop.relative_to(ROOT)), "crop_sha256": digest(crop)})
        cv2.imwrite(str(OUT / "overlays" / f"{key}.jpg"), overlay)
        results[key] = {"source": str(path.relative_to(ROOT)), "source_sha256": digest(path), "faces": records}
        print(f"{key}: {len(faces)} faces", flush=True)
    (OUT / "detections.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


def score():
    from recognizers import load_arcface

    detections = json.loads((OUT / "detections.json").read_text())
    labels = json.loads((OUT / "role_labels.json").read_text())
    # The labels must be explicit, complete and one-to-one within an image.
    for key, roles in labels["labels"].items():
        valid = set(range(len(detections[key]["faces"])))
        indices = [v for v in roles.values() if v is not None]
        if len(indices) != len(set(indices)) or not set(indices) <= valid:
            raise ValueError(f"Invalid role labels: {key}")
    model_path = ROOT / "evaluation/model-cache/models/buffalo_l/w600k_r50.onnx"
    expected = json.loads((ROOT / "evaluation/model-provenance.json").read_text())["extracted_models_sha256"][model_path.name]
    if digest(model_path) != expected:
        raise ValueError("ArcFace weights changed")
    embedder = load_arcface(model_path)
    embeddings = {}
    for key, image in detections.items():
        if digest(ROOT / image["source"]) != image["source_sha256"]:
            raise ValueError(f"Input image changed: {key}")
        embeddings[key] = []
        for face in image["faces"]:
            path = ROOT / face["crop"]
            if digest(path) != face["crop_sha256"]:
                raise ValueError(f"Face crop changed: {path}")
            embeddings[key].append(embedder.embed(cv2.imread(str(path))))

    cases = []
    for month in MONTHS:
        first = f"{month}_first"
        roles = list(labels["labels"][first])
        if any(labels["labels"][first][role] is None for role in roles):
            raise ValueError(f"Every anchor role needs an identified first-pass face: {first}")
        canon = np.stack([embeddings[f"reference_{r}"][0] for r in roles])
        anchors = np.stack([embeddings[first][labels["labels"][first][r]] for r in roles])
        for condition in CONDITIONS:
            key = f"{month}_{condition}"
            truth = labels["labels"][key]
            if set(truth) != set(roles):
                raise ValueError(f"Final roles differ from first pass: {key}")
            faces = np.asarray(embeddings[key]).reshape(-1, 512)
            methods = {}
            for name, refs in (("canonical", canon), ("scene_anchor", anchors)):
                methods[name] = score_assignment(refs, faces, roles, truth)
            cases.append({"month": month, "condition": condition, "roles": roles,
                          "visual_role_indices": truth, "face_count": len(faces), "methods": methods})
    result = {"method": "ArcFace and Hungarian one-to-one assignment; canonical portrait vs first-pass scene-face anchor",
              "target": "Experimenter-reviewed visual roles, not verified ground-truth biometric identities",
              "notes": "First-pass anchor requires an oracle/verified association. Role labels use scene cues; no independent blinded raters.",
              "weights_sha256": expected, "role_labels_sha256": digest(OUT / "role_labels.json"), "cases": cases}
    (OUT / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    with (OUT / "role_scores.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, lineterminator="\n", fieldnames=["month", "condition", "role", "visual_role_index",
            "canonical_assigned_index", "canonical_correct", "canonical_visual_role_cosine",
            "anchor_assigned_index", "anchor_correct", "anchor_visual_role_cosine"])
        writer.writeheader()
        for case in cases:
            for i, role in enumerate(case["roles"]):
                index = case["visual_role_indices"][role]
                can, anchor = case["methods"]["canonical"], case["methods"]["scene_anchor"]
                writer.writerow({"month": case["month"], "condition": case["condition"], "role": role,
                    "visual_role_index": index, "canonical_assigned_index": can["assigned_face"].get(role),
                    "canonical_correct": can["role_agreement"][role],
                    "canonical_visual_role_cosine": None if index is None else can["cosine_matrix"][i][index],
                    "anchor_assigned_index": anchor["assigned_face"].get(role),
                    "anchor_correct": anchor["role_agreement"][role],
                    "anchor_visual_role_cosine": None if index is None else anchor["cosine_matrix"][i][index]})
    for name in ("canonical", "scene_anchor"):
        vals = [v for c in cases for v in c["methods"][name]["role_agreement"].values() if v is not None]
        print(f"{name}: {sum(vals)}/{len(vals)} visual role matches")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("detect", "score"))
    args = parser.parse_args()
    {"detect": detect, "score": score}[args.action]()
