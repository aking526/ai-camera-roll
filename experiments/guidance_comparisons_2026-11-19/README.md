# Targeted edit experiments: report-ready results

This package adds **two generation iterations** to the existing portrait-retention
experiment and a separate **evaluation-method iteration**. These are pilot results,
not evidence of a generally better generator or a completed human study.

1. [Iteration 01: resupply Maya's portrait](../iteration_01_portrait_retention_2026-11-04/ANALYSIS.md)
   produced mixed results and an October wrong-person assignment.
2. [Iteration 02: boxed-face guidance](../iteration_02_box_guidance_2026-11-19/README.md)
   marked Maya's face on the input and asked the generator to remove the mark.
   One of eight box-guided outputs retained the red rectangle.
3. [Iteration 03: text-only role guidance](../iteration_03_role_guidance_2026-11-19/README.md)
   identified Maya by position and appearance without an image overlay. This avoided
   marker leakage, but the face-score and visual evidence still show tradeoffs.
4. [Evaluation iteration: first-pass scene anchors](../iteration_04_scene_anchor_evaluation_2026-11-19/README.md)
   compared two ways of pairing detected faces with scene roles.

## Experiments and controls

Four scenes (January, February, August and October) start from the exact same
saved first-pass images and canonical references used in iteration 01. May has
no second edit and is excluded. Each condition received the same object inputs,
portrait reference, base prompt and seed within each scene/seed pair. The box
condition changes the scene input **and** appends an instruction; the text
condition changes the instruction only. Both explicitly ask the generator to
preserve the other people's faces, so their effects cannot be attributed to the
location cue alone.

The first-seed portrait control is the saved iteration-01 output. Its base prompt,
all preprocessed input hashes and seed were checked against the original request
log. Because a provider need not reproduce the same image given a seed, a second
seed was then run for all three conditions in the same batch. Both seeds share
the same first-pass image for each scene: this is **eight paired edits per
condition**, not eight independent scenes. The work made 20 new image calls
(four box, four role text, twelve second-seed calls); actual billing was not queried.

## Results: Maya's visually located role

The table uses the ArcFace cosine between the canonical Maya portrait and the
**visually located left-hand role**, not the automatically assigned face. This
avoids repeating iteration 01's October wrong-person assignment. Role locations
were annotated by Codex from numbered overlays, not by independent blind raters.
The scores are not identity probabilities or accuracy percentages.

| Scene | Seed | Portrait only | Box + portrait | Role text + portrait |
| --- | ---: | ---: | ---: | ---: |
| January | 1 | 0.2496 | 0.2720 | 0.2283 |
| January | 2 | 0.1587 | 0.2673 | 0.1880 |
| February | 1 | 0.1743 | 0.4844 | 0.2661 |
| February | 2 | 0.0803 | 0.2097 | 0.2944 |
| August | 1 | 0.1106 | 0.1441 | 0.1387 |
| August | 2 | 0.1131 | 0.0860 | 0.2097 |
| October | 1 | 0.0696 | 0.2475 | 0.1535 |
| October | 2 | 0.1511 | 0.0979 | 0.1206 |
| **Mean, eight paired edits** | | **0.1384** | **0.2261** | **0.1999** |

Both changes scored higher than their paired portrait-only control in 6 of 8
edits. However, February seed 1's box output changed Maya to a more frontal
face and **kept the red rectangle**; its high portrait cosine is not evidence of
a good or faithful edit. October seed 1 appears to add glasses to the other
woman as well as to the intended cook in the guided outputs. These are Codex
visual observations, not independent ratings.

As a complementary diagnostic, the mean cosine from Maya's face in the shared
first pass to her visually located final role was **0.5047** for portrait-only,
**0.4355** for box and **0.4479** for role text. This measures resemblance to
the *generated starting face*, so it answers a different question from similarity
to the canonical portrait. Pose, occlusion, crop quality and the copied marker
can move either score. Do not equate either score with true identity fidelity.

| Figures | Initial seed | Second seed |
| --- | --- | --- |
| January | [comparison](figures/january_initial.jpg) | [comparison](figures/january_repeat.jpg) |
| February | [comparison](figures/february_initial.jpg) | [comparison](figures/february_repeat.jpg) |
| August | [comparison](figures/august_initial.jpg) | [comparison](figures/august_repeat.jpg) |
| October | [comparison](figures/october_initial.jpg) | [comparison](figures/october_repeat.jpg) |

The individual [role-score CSV](../iteration_04_scene_anchor_evaluation_2026-11-19/role_scores.csv),
[full matrices](../iteration_04_scene_anchor_evaluation_2026-11-19/results.json),
numbered detection overlays and role labels are preserved for inspection. The
second-seed inputs, prompts, results and request ledger are in
[guidance replication](../guidance_replication_2026-11-19/plan.json).

## Practical conclusion

Keep both generation changes experimental. Text guidance avoids the obvious red
rectangle but does not consistently improve every scene or prevent collateral
changes. The box offers no enforceable mask and can become part of the output.
The next validation step is blind independent role/identity and object-placement
review on more varied stories and first passes; do not choose a winner solely on
the score means above.

Rebuild the figures with `python examples/render_guidance_figures.py` using the
project environment. They use saved images and make no generation calls.
