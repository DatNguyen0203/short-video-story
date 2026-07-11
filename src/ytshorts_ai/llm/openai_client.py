from __future__ import annotations

import base64
import json
from dataclasses import dataclass

from openai import OpenAI

from ytshorts_ai.config import settings


@dataclass(frozen=True)
class OpenAIClients:
    text: OpenAI
    image: OpenAI


def get_openai_client() -> OpenAIClients:
    kwargs = {}
    if settings.openai_api_key:
        kwargs["api_key"] = settings.openai_api_key
    if settings.openai_base_url:
        kwargs["base_url"] = settings.openai_base_url
    client = OpenAI(**kwargs)
    return OpenAIClients(text=client, image=client)


def chat_json(model: str, system: str, user: str, temperature: float = 0.4) -> dict:
    """Best-effort JSON output from an OpenAI chat model."""
    client = get_openai_client().text
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=temperature,
        response_format={"type": "json_object"},
    )
    content = resp.choices[0].message.content or "{}"
    return json.loads(content)


def generate_image_base64(model: str, prompt: str, size: str, image_format: str = "png") -> bytes:
    """Generate an image and return raw bytes."""
    client = get_openai_client().image
    # The OpenAI Images API returns base64-encoded content for b64_json.
    result = client.images.generate(
        model=model,
        prompt=prompt,
        size=size,
        response_format="b64_json",
    )
    b64 = result.data[0].b64_json
    if not b64:
        raise RuntimeError("No image data returned from API")
    return base64.b64decode(b64)
