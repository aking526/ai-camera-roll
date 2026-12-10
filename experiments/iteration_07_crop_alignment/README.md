# Aligning saved photo repairs

December 10, 2026. We tested a translation step before compositing the January sketchbook, May cap and October mug repairs. The selection rule and six scoring locations were fixed in local commit `7ac5cbe` before we ran the comparison. The [protocol](protocol.md) and [source-pixel coordinates](bands.json) are included here.

| Archived scene | Selected offset (x, y) | Mean absolute RGB error on held-out strips, direct → aligned | Full inner boundary, direct → aligned |
| --- | --- | --- | --- |
| January | (0, 0) | 0.372 → 0.372 | 0.383 → 0.383 |
| May | (0, 0) | 1.148 → 1.148 | 1.091 → 1.091 |
| October | (0, 0) | 0.367 → 0.367 | 0.436 → 0.436 |

Each primary score averages 864 channel differences from the original photo, on two 36 × 4 strips. The fit uses a separate region outside the target. Each aligned output exactly matched the archived control. A visual A/B comparison would have presented the same image twice, so we omitted it. We retained direct placement as the default. The repair command accepts `--align-crop` to opt into the experiment.

## Known-shift diagnostic

After observing the three zero shifts, we tested the algorithm on displacements with known answers. We moved the resized candidate by three pixels horizontally, vertically, or both, in all eight directions, with edge replication. Each photo also had a zero-injection control. This uses the same three candidates. With alignment, 24/24 shifted inputs yielded the original undisturbed repair pixel for pixel, versus 0/24 with direct placement. All three zero controls reproduced the original. Inside the repair box, the average direct-placement RGB error over eight displacements was 14.710 in January, 17.609 in May and 13.688 in October against that scene's undisturbed repair. The aligned error was zero for all three.

Integer translations are the only distortion injected here. Natural scale changes, rotation or redrawing part of an object can behave differently. Detailed records include [natural results](results.json) and [known-shift results](stress-results.json).

## Reproduce

From the repository or extracted companion ZIP root, use Python 3.12+ with the project's dependencies. With uv installed, run:

```sh
uv sync --frozen
uv run python experiments/iteration_07_crop_alignment/run.py --check
uv run python experiments/iteration_07_crop_alignment/stress_test.py --check
```

These checks reuse the saved images and use zero generation calls. They validate input hashes, rebuild the controls, and compare the output pixels and numerical records to the saved results. If the project dependencies are already installed, `PYTHONPATH=src python` can replace `uv run python` for the two checks.
