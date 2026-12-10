# AI Camera Roll class presentation

[Presentation PDF](ai-camera-roll-demo.pdf) · [Editable Beamer source](ai-camera-roll-demo.tex) · [44-second demo video](demo-backup.mp4)

The [local demo](../demo_site/README.md#run) shows the saved photo comparisons.

## Ethan · The project and pipeline · 0:00–1:15

1. **Why generate a camera roll?** “Can we generate a sequence of photos where the same person and their belongings stay recognizable? We tested different ways to guide existing text-to-image models with their weights kept fixed, and explored how to measure consistency across photos. Each time a face or object reappears, we compare it with its reference image.”
2. **From a character brief to a camera roll.** Follow the arrows. “DeepSeek V4.1 Flash writes the story and plans which scenes to photograph. It also writes prompts for the reference portraits and objects, which FLUX.2 [klein] 4B turns into images. DeepSeek then writes the instructions for each scene’s image-generation passes, and FLUX.2 uses those prompts and references to make the photos.”
3. **From a story to one planned photo.** “The first call takes the character brief and the requested number of years, then returns a life story. The second takes the full story and the requested photos per year, then returns a plan of dated scenes. This January entry lists the people and objects the image generator will need.”
4. **Reference images for the album.** “We generate one reference for each recurring person or object, then reuse it whenever that person or object appears in a scene.”
5. **How a photo gets built.** “The first pass uses all four image slots for Maya, Jonah, the cap and the sketchbook. The next pass reuses that photo and supplies the mug reference. The first prompt asked to leave the mug out, but both outputs show two mugs. We can control which references we supply, and we still have to inspect the result.”

## Tanay · Scoring and face guidance · 1:15–2:55

<!-- Notes for the two hidden repair slides.
6. **What should change in this photo?** “FLUX.2 built the kitchen scene, then we asked it to add the cap and the mug. The cap is on the hook, and the mug is missing. We drew this box by hand around the windowsill. We give Gemini the mug reference and ask it to leave the rest of the photo alone.”
7. **How a local photo repair works.** Point to the sill, then Jonah’s glass. “When Gemini edits the whole photo, it adds the mug to the sill and also turns the glass into a mug. For the region-locked version, we send Gemini the mug reference and a crop that extends beyond the box so it can see the surroundings. We take the edited crop and blend it into the original only inside the box. A 10-pixel fade softens the edge, and the original glass stays in place.”
-->

6. **How we score faces and objects.** “We find and crop the face or object, then compare it with its reference. In January, Maya’s face score went from 0.446 to 0.145 after the edit. We score objects separately. The cap is seen from a different angle and under different lighting, which could lower its similarity score.”
7. **Guiding face edits.** “All three February edits use Maya’s portrait. SCRFD detects faces in the starting photo. The experimenter visually checks that the left-hand person is Maya, and our script pads that detection box and draws it in red. We also tried describing her position, clothing, and action in the prompt. The box-guided result kept the red outline.” The box experiment log gives no name for the pre-edit reviewer. The separate evaluation records Codex as the annotator of the scene roles. [Box guidance plan](../experiments/iteration_02_box_guidance_2026-11-19/plan.json) · [Visual role labels](../experiments/iteration_04_scene_anchor_evaluation_2026-11-19/role_labels.json)

## Alistair · Other experiments and closing takeaways · 2:55–4:40

8. **What else we tried.** “We tested how face scores move when we change lighting, pose, resolution or occlusion on the same portrait. We also tried supplying the portrait again in the second pass, compared face matching methods, and used a hand mask to keep Maya’s fingers intact during a sketchbook repair.”
9. **Closing takeaways.** “Automated scores capture different aspects of consistency. Human review is still likely the best way to judge an album as a whole. With more budget, we’d compare FLUX.2 and Nano Banana 2 on full albums.”

## Evidence for questions

- The January face scores compare each pass with the same portrait. Pose and face selection can affect that score. In a separate comparison, mean object similarity was 0.3064 for the original second pass and 0.3045 when Maya’s portrait was reintroduced. The means cover the 10 of 11 requested object appearances detected in both outputs. [Submitted midterm report](../output/pdf/midterm_project_report.pdf)
- Each region-repair condition used one unseeded Gemini 3.1 Flash Image sample per scene. The crop condition also asked the model to maintain the framing. Exact off-target counts were 10,911, 90,677 and 12,429 at the 24-level threshold. Even under exact RGB comparison the region-locked outputs had zero differences outside the box. [Three-scene comparison](../experiments/iteration_05_region_repair/README.md)
- The hand calculation covers 9,092 pixels inside the repair rectangle, including 744 partially protected edge pixels. The counts fell from 2,602 to 262 at the same threshold. Every remaining change was on the blended edge. The drawing comparison uses exact RGB equality against the earlier repair. [January measurements](../experiments/iteration_06_finger_protection/README.md)

To rebuild the Beamer PDF with Tectonic, run `python3 demo_deck/build.py` from the repository root.
