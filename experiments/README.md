# Evaluation iterations

These folders preserve dated experiment results. New experiments belong in new
folders; they should not overwrite earlier images or scores.

| Record | Question | Outcome |
| --- | --- | --- |
| [Iteration 01: portrait retention](iteration_01_portrait_retention_2026-11-04/README.md) | Does resupplying Maya's portrait during the second pass reduce facial drift? | Partial numerical recovery in three scenes, wrong-person editing in October, and no average object-similarity gain. |
| [Iteration 02: box guidance](iteration_02_box_guidance_2026-11-19/README.md) | Does marking the intended face help target the edit? | Higher portrait cosine in 6/8 paired edits, but one visible box leak and lower mean first-pass-face similarity. |
| [Iteration 03: role-text guidance](iteration_03_role_guidance_2026-11-19/README.md) | Can a position and appearance cue guide the edit without drawn markers? | Higher portrait cosine in 6/8 paired edits, with visual and face-similarity tradeoffs. |
| [Evaluation iteration: scene anchors](iteration_04_scene_anchor_evaluation_2026-11-19/README.md) | Can first-pass faces help track scene roles? | 77/77 visual role matches versus 60/77 for canonical portraits on a small, manually initialized and unblinded pilot. |

The historical pilot remains in `output/` and `evaluation/results/`. Its images
and scores are also included in the self-contained iteration package for sharing.
The [combined comparison](guidance_comparisons_2026-11-19/README.md) contains
figures, paired results, controls and limitations. These iterations have not
been validated as general improvements, and the evaluation iteration is distinct
from a generation change.
