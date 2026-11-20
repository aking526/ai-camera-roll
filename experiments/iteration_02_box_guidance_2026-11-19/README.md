# Iteration 02: boxed-face guidance

**Question:** Can visually marking the intended person help the model apply Maya's
portrait to the correct face during an object-addition edit?

We used SCRFD detections from iteration 01's shared first-pass images, visually
checked that face index 0 was Maya's intended role in all four scenes, and drew
an 8-pixel red rectangle around a 15%-expanded face box. The marked scene, the
same object and portrait references, and an appended instruction identifying
the boxed person were sent to the existing image model. The prompt asked the
model to preserve other faces and remove the red rectangle. This is a visual cue,
not segmentation or a hard editing mask. Target selection here is manual-assisted.

Against the portrait-reference control, Maya's *visually located role* had a
higher canonical-portrait ArcFace cosine in **6 of 8** paired edits across four
scenes and two seeds; the mean was 0.2261 vs 0.1384. The first February output
copied the red rectangle into the image (1 of 8 box-guided images by Codex visual
inspection), and that same face became more frontal. Mean similarity to the
first-pass face was lower (0.4355 vs 0.5047). These metrics and examples show a
tradeoff, not a verified overall improvement; no independent blind identity or
quality ratings were collected. [All comparisons and details](../guidance_comparisons_2026-11-19/README.md).

`plan.json` records source hashes, detector and drawn boxes, ordered inputs,
preprocessed input hashes, prompt and seed. `requests.json` records four
completed calls and output hashes. `inputs/` and `images/` preserve the exact
marked inputs and results. The second-seed replication is in
[`../guidance_replication_2026-11-19`](../guidance_replication_2026-11-19/plan.json).

Rebuild and verify the existing plan with `.venv/bin/python experiments/run_box_guidance.py`.
`--run` is needed to make generation calls on a fresh experiment; it caps calls
at four and will not retry an interrupted or failed call automatically. Do not
overwrite this frozen record with another experiment.
