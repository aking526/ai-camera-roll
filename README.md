# AI Camera Roll

AI Camera Roll turns a character description into a fictional life story and a
chronological photo album. It uses a shared catalog of people and belongings to
plan the photos and generate reusable visual references for recurring subjects.

## Setup

Install Python 3.12 or newer and [uv](https://docs.astral.sh/uv/). From the
repository root, run:

```bash
uv sync --locked
cp .env.example .env
```

Set `OPENCODE_GO_API_KEY` and `OPENCODE_GO_MODEL` for story generation and image
prompt writing. Use the bare model ID for OpenCode Go's Chat Completions endpoint.
For image generation, also set `CLOUDFLARE_ACCOUNT_ID` and
`CLOUDFLARE_API_TOKEN` with Workers AI read and edit permissions. The template
sets `CLOUDFLARE_IMAGE_MODEL` to the model supported by the adapter. Shell
environment variables take precedence over values in `.env`.

## Generate an album

```bash
uv run python examples/generate.py
uv run python examples/generate_images.py
```

The first command writes the example story, shared catalog, and photo ideas to
`output/camera_roll.yaml`. Edit the character description in
`examples/generate.py` to generate a different story. The second command reads
the YAML and writes images and a manifest to `output/images/`.

The image pipeline generates canonical portraits and object references before
rendering each photo. If a photo needs more than four references, the pipeline
uses the current photo as the first input of an additional pass and adds more
references in the remaining slots. `output/images/manifest.yaml` records the
prompts, ordered inputs, seeds, and completion status. Final photos and
intermediate passes are saved under `output/images/photos/`.

Rerun the image command with the same source and settings to resume an
interrupted run. Use a fresh output directory if you change the source,
models, prompts, or seed:

```bash
uv run python examples/generate_images.py \
  --source output/camera_roll.yaml --output output/new-run --seed 42
```

## Python API

```python
from ai_camera_roll import (
    CloudflareImageModel,
    OpenCodeGoLLM,
    generate_camera_roll,
    generate_images,
)

llm = OpenCodeGoLLM("your-chat-completions-model")
result = generate_camera_roll(
    "Maya is an architecture student in Philadelphia who cycles on weekends.",
    llm=llm,
    years=1,
    photos_per_year=3,
)
manifest = generate_images(
    result,
    llm=llm,
    image_model=CloudflareImageModel(),
    output_dir="output/images",
    seed=42,
)
```

Use `generate_story` and `generate_photos` to run the text stages independently.
The prompt templates live in `src/ai_camera_roll/prompts/` and ship with the
package.

## Verification

```bash
uv run pytest
uv build
```

Tests use fake providers or mocked HTTP requests and run without credentials.
