# AI Camera Roll class presentation

[Presentation PDF](ai-camera-roll-demo.pdf) · [Editable Beamer source](ai-camera-roll-demo.tex) · [44-second demo video](demo-backup.mp4)

Start the [local server](../demo_site/README.md#run) before class and leave [October’s kitchen](http://127.0.0.1:5812/repair.html#october) open. The comparisons use saved photos. The timing below allows 45 seconds for the demo and finishes at 4:40.

## Ethan · The project and pipeline · 0:00–1:15

1. **Why generate a camera roll?** “A writer might describe Maya in one sentence and want to see her at work, on a bike ride, and at home. Each photo can look convincing on its own. Put them side by side and you can ask a harder question. Do you recognize the same person and her belongings months later?” The album gives us a way to study that question.
2. **From a prompt to five photos.** Follow one example through the diagram. “We started with a 24-year-old architecture student in Philadelphia. A language model writes her story, then selects dated moments and lists the people and objects each needs. We generate a portrait or object photo once and reuse it as a reference. FLUX.2 can take four reference images per call. When a scene needs another pass, the previous photo takes one slot and we supply more references in the others.” This album took nine scene-generation passes for five photos.

## Tanay · Measuring drift and testing a repair · 1:15–2:55

3. **The midterm baseline.** “SCRFD finds the face. ArcFace describes it as a vector, and we compare that vector with Maya’s reference portrait. January fell from 0.446 to 0.145 after the second pass. We supplied Maya’s portrait again, then tried marking her face or describing her role. Each cue improved the portrait score in six of eight comparisons, while the edited face looked less like the starting face on average by the same measure. For objects, Grounding DINO locates the object and DINOv2 compares it with its reference.” In a separate midterm portrait-retention trial, the mean object score stayed near 0.30 for both methods. Neither score measures the quality of the whole picture.
4. **Post-midterm iteration 1.** Point to the sill, then Jonah’s glass. “October called for a chipped blue mug on the windowsill. Gemini added it when we sent the whole frame, but it also turned Jonah’s glass into another mug. We tried sending a crop around the window and blending only our selected box back into the original. The mug appears on the sill and the glass stays where it was.” Both versions used the same starting photo, object reference, model and core request.
5. **What changed outside the box?** “We counted a pixel if any red, green or blue value shifted by at least 24 on the 0–255 scale. The full-frame edits changed about 11,000 pixels in January, 91,000 in May and 12,000 in October outside the intended box. The region-locked versions changed zero. The compositor enforces that boundary. We still have to inspect what happens inside it.”

## Alistair · Protecting the fingers and showing the result · 2:55–4:40

6. **Post-midterm iteration 2.** “January shows where the rectangle fell short. It opened the sketchbook, but it also redrew Maya’s fingers on the cover. We kept the same saved model output, traced the visible hands on the original and blended the original pixels back along the hand edge. The share of marked hand pixels that changed dropped from 28.6% to 2.9%, including the edge. All 8,400 pixels in our drawing sample still matched the previous repair exactly.” This test isolates the mask change and required no new generation.
7. **Live comparison and limits.** In October’s kitchen, choose **Full-frame edit** and drag the divider across the glass by Jonah’s bowl. Switch to **Region-locked edit** and compare the same spot. Allow 45 seconds, including the switch from the slides. The [January comparison](http://127.0.0.1:5812/repair.html#january) is available for questions. Close with “We tested three regions in one album and traced one pair of hands. Our next test would give unfamiliar albums to independent viewers and ask whether the edit fixed the requested detail and still looked natural.”

## Evidence for questions

- The January face scores compare each pass with the same portrait. Pose and face selection can affect that score. In a separate comparison, mean object similarity was 0.3064 for the original second pass and 0.3045 when Maya’s portrait was reintroduced. The means cover the 10 of 11 requested object appearances detected in both outputs. [Midterm report](../midterm_report_draft_2.tex)
- Each region-repair condition used one unseeded Gemini 3.1 Flash Image sample per scene. The crop condition also asked the model to maintain the framing. Exact off-target counts were 10,911, 90,677 and 12,429 at the 24-level threshold. Even under exact RGB comparison the region-locked outputs had zero differences outside the box. [Three-scene comparison](../experiments/iteration_05_region_repair/README.md)
- The hand calculation covers 9,092 pixels inside the repair rectangle, including 744 partially protected edge pixels. The counts fell from 2,602 to 262 at the same threshold. Every remaining change was on the blended edge. The drawing comparison uses exact RGB equality against the earlier repair. [January measurements](../experiments/iteration_06_finger_protection/README.md)

To rebuild the Beamer PDF with Tectonic, run `python3 demo_deck/build.py` from the repository root.
