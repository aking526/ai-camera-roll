# AI Camera Roll · Class presentation

[Present the six-slide PDF](ai-camera-roll-demo.pdf) · [Play the local backup video](demo-backup.mp4)

Use the PDF full screen. Before class, start the [demo server](../demo_site/README.md#run) from this checkout and open [October’s kitchen](http://127.0.0.1:5812/repair.html#october) in a browser tab. The talk uses saved photographs. It works without an image API key. If the browser is unavailable, play the short MP4 locally and talk over it.

## Four-minute walkthrough

Suggested speaker handoffs are below. The clock includes the live comparison.

| Time | Slide and speaker | What to say or show |
|---|---|---|
| 0:00–0:25 | 1 · Ethan | “These look like photos that one person might have on her phone. We invented that person. Her name is Maya, and the question was whether you’d still recognize her and her belongings months later.” |
| 0:25–1:05 | 2 · Ethan | Read the first sentence about Maya. Explain how the program turns it into a year of events, picks scenes to photograph, and makes reference pictures for the people and objects that return. Point from the reference cap to the one Maya wears in May. At midterm, a second editing pass sometimes made Maya’s face look less like her portrait. That led us to ask how much of a picture an editor should be allowed to change. |
| 1:05–1:35 | 3 · Tanay | Pause on the October photo and let the room look for both mugs. “The story put Maya’s blue mug on the windowsill. Asking the model to fix the whole photo did put it there. Look down by Jonah’s bowl, though. That used to be a clear glass.” |
| 1:35–2:20 | 4 · Tanay | Read the two rows across. “We marked the sill, sent a larger crop so the model could see the window, and pasted back only what fit inside our rectangle.” Point out that there is still a mug on the sill in the last column, and the original glass is back. Across three saved scenes, we checked every pixel outside the rectangle. All of them matched. |
| 2:20–3:15 | 5 · Alistair | “In January, opening the sketchbook worked, but her fingers were inside the box too.” Point to the fingertip against the page in the middle close-up. “We traced the hands on the original and reused the exact same book edit. Including the blended edge, the share of the marked hand area that changed fell from about 29% to 3%.” Show the drawing in the last two photos. A person picked the mask for this one photo. |
| 3:15–4:15 | 6 · Alistair or Ethan | Click **October’s kitchen** or switch to the open browser tab. Select **Full-frame edit** and drag the divider across the glass on the table. Switch to **Region-locked edit** and repeat. The glass stays put. If time permits, open January’s finger comparison. Close with one open question: “Can someone unfamiliar with Maya make equally convincing edits in a different album?” |

## Evidence for questions

- [Midterm report](../midterm_report_draft_2.tex). In January the original first-pass face scored 0.446 against Maya’s portrait and fell to 0.145 after editing. These are historical cosine similarities. In October, an evaluator also assigned another person’s face score to Maya.
- [First post-midterm comparison](../experiments/iteration_05_region_repair/README.md). Each pair used the same photo, object reference, requested change and Gemini image model. The cropped version also received a framing instruction. Each condition has one unseeded output per scene. The result describes these workflows and verifies where the code can write. It does not measure how natural a repair looks.
- [Second post-midterm comparison](../experiments/iteration_06_finger_protection/README.md). The full marked area inside the original rectangle contains 9,092 pixels. Of them, 2,602 changed by at least 24 in a color channel before and 262 afterward. All 262 remaining changes were on the blended edge. All 8,400 pixels in the sampled drawing still matched the first repair exactly. One photo, one hand-drawn mask, no new model output or independent human rating.
- The backup shows the saved viewer. Generating a fresh life story or identifying hands automatically is outside the demonstration.

To rebuild the PDF from the repository root, run `uv run --with reportlab python demo_deck/build.py`. The class deck uses the project's own photos. The pairing of wide shots with details draws on [Aperture’s interview with photobook designer Stuart Smith](https://aperture.org/editorial/design-photobook/). The short headlines and visual comparisons follow [Penn State’s guide to explaining technical work with visual evidence](https://writing.engr.psu.edu/assertion_evidence_EA.html).
