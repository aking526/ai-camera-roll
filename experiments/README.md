# Evaluation iterations

The [final report](../output/pdf/final_project_report.pdf) covers the original
five-photo baseline, the midterm experiments, and three subsequent repair studies.

## Post-midterm experiments

| Experiment | Comparison | Result |
| --- | --- | --- |
| [Region-locked repair](iteration_05_region_repair/README.md) | Whole-photo edit versus editing a cropped region in January, May, and October | The locked edits preserved every pixel outside the selected region in all three photos. |
| [Hand protection](iteration_06_finger_protection/README.md) | The same January sketchbook edit, with and without a hand mask | Pixels changing by at least 24 levels in the finger patch fell from 244/400 to 0/400. All 8,400 pixels in the drawing patch matched the earlier repair. |
| [Crop alignment](iteration_07_crop_alignment/README.md) | Direct placement versus translation alignment on three saved repairs | Both methods produced identical photos in all three cases. Alignment recovered the original repairs in all 24 deliberately shifted tests. |

## Midterm experiments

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
