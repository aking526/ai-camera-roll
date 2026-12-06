# January sketchbook · Protect the fingers

The rectangular repair opened Maya’s sketchbook and exposed a pencil drawing. It also redrew the hands resting on the cover. A fixed 20 × 20 patch on one finger had 244 visibly changed pixels under the same threshold used in the [region-repair study](../iteration_05_region_repair/README.md). This prompted the second post-midterm iteration.

[Presentation figure](january-comparison.png) · [Full repaired photo](finger-protected.png) · [Previous rectangular repair](../../demo_site/dist/repair-study/january/locked.png) · [Original photo](../../output/images/photos/000_year_1_month_01.png)

## Change to the pipeline

We manually traced the visible hands on the original January photograph and refined the contact edge to exclude dark cover pixels. The [grayscale mask](protection-mask.png) is in source-image coordinates. White protects the original pixels, black allows the existing rectangular repair, and intermediate values blend along the edge. The repair tool accepts this optional mask with `--protect-mask`.

We reused the January source, saved model candidate, repair rectangle and 16-pixel rectangular feather from commit `55459a2`. Before applying the hand mask, the replay verifies the three input hashes and reproduces the previous repair pixel for pixel. This comparison required zero model calls.

## Results

| Measurement | Rectangular repair | With finger protection |
|---|---:|---:|
| Pixels changed in the previously identified finger patch | 244 / 400 (61%) | 0 / 400 |
| Pixels changed in the traced hand area inside the rectangle | 2,092 / 8,348 (25.1%) | 0 / 8,348 |
| Pixels in the drawing patch identical to the rectangular repair | 8,400 / 8,400 | 8,400 / 8,400 |
| Pixels changed anywhere outside the repair rectangle, exact RGB | 0 | 0 |

The first two rows compare with the original photograph. A pixel counts as changed if any RGB channel differs by at least 24 on the 0–255 scale. The hand-area count includes fully protected pixels and excludes the partial boundary. Under an exact RGB comparison, 8,131 of those pixels differed before protection and zero differed after. All pixels outside the hand mask matched the previous repair exactly.

The book check uses a 120 × 70 patch in the drawing. Of its 8,400 pixels, 7,689 had changed from the closed book by at least 24 levels, so preserving this patch retained a substantial part of the edit. The middle and right photos show the drawing; the close-ups show the recovered fingertip. Exact preservation follows from compositing. This is one manually marked case, with no independent visual-quality rating.

## Offline replay

From the repository root, run with the project’s Python environment:

```sh
PYTHONPATH=src python experiments/iteration_06_finger_protection/run.py
python experiments/iteration_06_finger_protection/figure.py
```

[Recorded measurements, crop coordinates and hashes](results.json)
