"""Square image editing through OpenRouter's dedicated Image API."""

import base64
import os
from collections.abc import Sequence

import httpx
from dotenv import load_dotenv

from .images import ImageModel, ImageResponseError, png_bytes


class OpenRouterImageModel(ImageModel):
    model = "google/gemini-3.1-flash-image-preview"

    def __init__(self, *, api_key: str | None = None, timeout: float = 180) -> None:
        load_dotenv(".env", override=False)
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not self.api_key:
            raise ValueError("Set OPENROUTER_API_KEY or pass api_key explicitly.")
        self.timeout = timeout

    def generate(
        self,
        prompt: str,
        *,
        references: Sequence[bytes] = (),
        width: int = 1024,
        height: int = 1024,
        seed: int | None = None,
    ) -> bytes:
        if not prompt.strip():
            raise ValueError("Image prompt must not be empty.")
        if (width, height) != (1024, 1024) or seed is not None:
            raise ValueError("This OpenRouter adapter requests square 1K output without a seed.")
        if len(references) > 14:
            raise ValueError("This model accepts at most 14 reference images.")

        def reference(content: bytes) -> dict:
            encoded = base64.b64encode(png_bytes(content)).decode("ascii")
            return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}}

        response = httpx.post(
            "https://openrouter.ai/api/v1/images",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "prompt": prompt,
                "aspect_ratio": "1:1",
                "resolution": "1K",
                "n": 1,
                "output_format": "png",
                "input_references": [reference(content) for content in references],
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        try:
            encoded = response.json()["data"][0]["b64_json"]
            return png_bytes(base64.b64decode(encoded, validate=True))
        except (ValueError, TypeError, KeyError, IndexError) as error:
            raise ImageResponseError("OpenRouter did not return a decodable embedded image.") from error
