# Iteration 03: text-only role guidance

**Question:** Can an explicit scene-specific description target Maya without the
visual marker leaking into the photo?

Based on the box artifact, we kept the portrait-reference control's image inputs
unaltered and appended a short description of Maya's position, clothing and/or
activity to the edit prompt, plus an instruction to preserve the other faces.
Descriptions were set manually from the shared first-pass images; this is not an
automatic localization pipeline. The prompts and all input hashes are in
`plan.json`, and `requests.json` records the four initial completed calls. The
[second-seed batch](../guidance_replication_2026-11-19/plan.json) supplies four
more paired outputs and their same-batch controls.

Maya's visually located role scored higher against her canonical portrait in
**6 of 8** paired edits (mean 0.1999 vs 0.1384 for portrait-only). Its mean
similarity to the shared first-pass face fell from 0.5047 to 0.4479. Those are
uncalibrated cosine scores influenced by pose and visibility, not identity
accuracy. No red marker was added to these inputs. In the first October output
the other woman also appears to gain glasses, so text guidance does not establish
that collateral face changes have been eliminated. Visual observations are by
Codex and are not independent human ratings.

See the [comparison tables, caveats and figures](../guidance_comparisons_2026-11-19/README.md)
and the [evaluation-method study](../iteration_04_scene_anchor_evaluation_2026-11-19/README.md).
Prepare/verify the plan with `.venv/bin/python experiments/run_role_guidance.py`;
`--run` on a fresh record makes at most four calls and never retries failures.
