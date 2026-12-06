# Iteration 05 · Region-locked photo repair

The earlier portrait-retention trial supplied Maya’s portrait during a whole-photo edit. In October the face matcher assigned Maya’s score to the person in the center, although Maya was cooking on the left. Here we test a different question. Can we fix a story detail without disturbing the rest of the photograph? The model sees the neighborhood of a defect, and the compositor can write only inside a user-selected box.

## Three paired edits

Each pair starts from the same Maya photo and uses the same object reference, core instruction and Gemini 3.1 Flash Image model through OpenRouter. The full-frame control sends the complete photo. The locked edit supplies an overlapping context crop, asks the model to hold the crop geometry, and blends only the selected pixels back into the original. This compares two complete editing workflows. The model is unseeded and we recorded one output per condition.

| Scene | Story detail | Outside-box pixels with a channel change of at least 24 out of 255 |
| --- | --- | ---: |
| January | Open the sketchbook to a cornice drawing | Full-frame 10,911 / locked 0 |
| May | Add the bike-grease smear to Maya’s cap brim | Full-frame 90,677 / locked 0 |
| October | Put Maya’s chipped blue mug on the windowsill | Full-frame 12,429 / locked 0 |

All three locked PNGs also have **zero** outside-box differences with an exact RGB comparison. The 24-level cutoff gives a second view of drift that tolerates small pixel changes. It measures image differences, not identity or visual quality. The full-frame October output added a mug to the sill and turned the glass by Jonah into a second blue mug. The locked output left that glass alone. These are visual observations from the saved examples. A badly aligned crop can still leave a visible seam or an incorrect target inside the box. The editor relies on a human to choose the region and inspect the result.

## Evidence and replay

- [Open the comparison](http://127.0.0.1:5812/repair.html#october) after starting the local demo server.
- [Saved evidence](../../demo_site/dist/repair-study/evidence.json) records model, exact prompts, reference files, repair rectangles, context crops, file hashes and decoded pixel counts. Each case directory contains the full-frame edit, the raw local candidate and the locked composite.
- Replay the compositor and compare the recomputed prompts, hashes and counts with the saved evidence. Verification leaves the archived files intact and makes no API calls.

  ```bash
  uv run python experiments/iteration_05_region_repair/run.py --check
  ```

- To run a new sample, pass a fresh directory with `--output` and set `OPENROUTER_API_KEY` locally. This makes six image requests. New samples can differ.
