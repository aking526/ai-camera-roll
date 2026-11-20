# Evaluation iteration: scene-anchored face assignment

## Problem and change

The existing evaluator matches scene faces to canonical portraits using ArcFace
cosine and maximum-total one-to-one assignment. On the original October
portrait-reference edit, this paired Maya with the center person rather than the
left-hand cook. That pairing reports 0.2039, while the intended cook's cosine is
0.0696. A high assigned score can therefore describe the wrong scene role.

The new diagnostic keeps the detector, aligned crops, ArcFace weights and
assignment algorithm fixed, but replaces canonical portraits with **the same
characters' visually identified first-pass faces from that scene**. This asks
whether we can track roles through an edit. The first-pass role-to-face mapping is
supplied by an experimenter; the final role labels are used only for comparison,
not by either matcher. This is a best-case, manually initialized tracker, not an
end-to-end identity verifier.

## Result

On four scenes, two seeds, three portrait-conditioned editing methods, and the
four original no-portrait control outputs, the detector found all **77 expected
face appearances in 28 final images**. Canonical matching agreed with the visual
role labels for **60/77** appearances; scene-anchored matching agreed for
**77/77**. For the 24 portrait-conditioned images alone, the counts are **49/66**
and **66/66**, respectively. These are role-assignment agreement counts, not
biometric identity accuracy. Source inputs repeat: the 28 images derive from
only four first-pass scenes and the outputs mostly preserve position and pose.
The scene anchor therefore has a substantial same-scene advantage over canonical
portraits. It does not establish that a generated face actually resembles the
intended identity, nor handle a wrong first-pass role label or a newly appearing
person.

All visual role annotations were made by Codex with scene position, clothing and
action after inspecting numbered overlays; they are unblinded and are not an
independent human ground truth. See `role_labels.json` and `overlays/`. The
October center person may acquire Maya-like features, but is still labeled by
the center person's *scene role*. All detections and crop/source hashes are in
`detections.json`; all pairwise matrices and selected assignments are in
`results.json`; `role_scores.csv` has individual comparisons. Canonical scores on
the eight original control and portrait output images match the earlier saved
evaluation within 1e-7 cosine.

## Recompute

Install the local face-evaluation environment and checksum-verified InsightFace
weights as described in [evaluation/README.md](../../evaluation/README.md).
The saved images from iterations 01–03 and the second-seed replication are
required. From the repository root:

```sh
evaluation/.venv/bin/python evaluation/scene_anchor_study.py detect
# Inspect overlays and role_labels.json before changing any labels.
evaluation/.venv/bin/python evaluation/scene_anchor_study.py score
evaluation/.venv/bin/python -m pytest evaluation/test_scene_anchor_study.py -q
```

This runs offline on CPU and does not make image-generation calls. A missing
visual role is null and excluded from the role-agreement denominator; it is not
silently counted as a match. No such missing labels occurred in this pilot.
