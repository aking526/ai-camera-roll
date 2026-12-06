# AI Camera Roll class presentation

[Open the slides](ai-camera-roll-demo.pdf) · [Play the 44-second backup](demo-backup.mp4)

Start the [local server](../demo_site/README.md#run) and leave [October’s kitchen](http://127.0.0.1:5812/repair.html#october) open in a browser tab. The demo uses saved photos. If you switch to the backup, talk over the video.

## Speaker notes

The target is 4 minutes 25 seconds, including the live demo.

### Ethan · Slides 1–2 · 0:00–1:20

1. “This is Maya in January, May and October. All we gave the program was a description of her. A writer could keep an album like this beside a draft. We wanted to see whether you’d still recognize Maya and her things when she went from her studio to a bike ride.” With enough albums, researchers could also study whether AI can pick out someone’s routines from their photos. That’s a possible use for a future dataset.
2. “Our prompt began, ‘Maya is a 24-year-old architecture student in Philadelphia.’” A language model writes her story and picks moments to photograph. It makes a list of the people and objects in each scene. Point to the portrait and cap. “We generate those pictures once. To make the May photo, we send the image model the river scene and its references. If they won’t all fit in one pass, we edit the first image with the rest.”

### Tanay · Slides 3–4 · 1:20–2:30

3. “The October story calls for Maya’s blue mug on the windowsill. It was missing, so we asked the model to add it.” Give people a second to find it. “Now look down by Jonah’s bowl. His glass turned into a mug too.”
4. Follow the glass across the bottom row. “Here’s the original glass. Here’s what happened when the model could edit the whole photo. On the right we gave it a close-up of the window, but only copied the windowsill back. Now Maya has her mug and Jonah still has his glass.” We tried that on three photos and compared each with its original. Every pixel outside the box matched.

### Alistair · Slides 5–6 · 2:30–4:25

5. “That box worked until something we wanted to keep was inside it. Look where Maya’s fingertip meets the book. The sketch is there, but part of her finger disappeared.” Point from the middle close-up to the right. “We reused that book edit and traced her hands on the original photo. In the area we marked, about 29% of the pixels had changed before. Afterward it was about 3%, including the edge.” We traced this one by hand.
6. Open **October’s kitchen**. Choose **Full-frame edit** and drag the divider across the glass by the bowl. Switch to **Region-locked edit** and drag it back across the same spot. If someone asks about the hand, open [January’s comparison](http://127.0.0.1:5812/repair.html#january). “Next we’d hand someone a different album and see what they can fix.”

## Numbers to have handy

- The January face score fell from 0.446 on the first pass to 0.145 after the original edit. Both compare Maya’s face with her reference portrait. In October the evaluator also picked the wrong person for her score. Those findings were in the midterm. [Midterm report](../midterm_report_draft_2.tex)
- For the mug, both versions started with the same photo, object reference, requested edit and Gemini model. The crop version also asked the model to preserve its framing. We saved one output per method per scene. The pixel checks tell us what stayed put. Whether the repair looks natural still takes a separate judgment. [Three-scene comparison](../experiments/iteration_05_region_repair/README.md)
- For the hand, we counted a pixel when at least one color channel shifted by 24 levels out of 255. The count fell from 2,602 to 262 out of 9,092 marked pixels. The 262 were all on the blended edge. All 8,400 pixels in the sampled part of the drawing matched the previous repair exactly. We reused the saved book edit for both versions. [January measurements](../experiments/iteration_06_finger_protection/README.md)

To rebuild the PDF from the repository root, run `uv run --with reportlab python demo_deck/build.py`.
