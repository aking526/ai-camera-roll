# AI Camera Roll demo deck

[Open the eight-slide PDF](ai-camera-roll-demo.pdf). It introduces Maya’s album, follows October’s mug through both editing workflows, and ends on the live comparison.

Build from the repository root:

```bash
uv run --with reportlab python demo_deck/build.py
```

For the live segment, start the [local demo server](../demo_site/README.md#run) before presenting. Open October from the last slide. Drag the divider left, point out the mug on the sill, then choose **Full-frame edit** and enable **Highlight changes**. The glass next to Jonah gives the audience a second place to look. If time allows, show January’s sketchbook. The model receives a wider crop than the rectangle the compositor can change.
