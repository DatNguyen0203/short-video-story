from __future__ import annotations

import base64
import json
import time
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

from openai import OpenAI, BadRequestError
from rich.console import Console
from sqlalchemy import select

from ytshorts_ai.config import settings
from ytshorts_ai.db import get_session
from ytshorts_ai.llm.openai_client import chat_json
from ytshorts_ai.models import Script, Section

console = Console()

# A global "visual bible" to reduce style drift across shots.
VISUAL_BIBLE = """Cinematic documentary still frame for a YouTube Short.
Vertical 9:16 composition, photorealistic, consistent subject identity and wardrobe across all frames.
Natural skin texture, filmic lighting, subtle film grain, shallow depth of field, realistic props.
No text, no captions, no watermarks, no logos, no modern UI overlays.
"""


# ---------- Helpers ----------

def _openai_client() -> OpenAI:
    """
    Build an OpenAI client that won't crash if OPENAI_BASE_URL is blank
    or missing scheme.
    """
    base_url = getattr(settings, "openai_base_url", None)
    if base_url:
        base_url = str(base_url).strip()
        if base_url:
            parsed = urlparse(base_url)
            if not parsed.scheme:
                raise RuntimeError(
                    f"OPENAI_BASE_URL must include http:// or https:// (got: {base_url!r}). "
                    "Either fix it or remove it from your .env."
                )
        else:
            base_url = None
    else:
        base_url = None

    return OpenAI(api_key=settings.openai_api_key, base_url=base_url)


def _save_b64_png(b64_data: str, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(base64.b64decode(b64_data))


def _write_prompt_sidecar(out_path: Path, payload: dict) -> None:
    sidecar = out_path.with_suffix(".prompt.json")
    sidecar.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _is_moderation_block(err: Exception) -> tuple[bool, str]:
    """
    Returns (is_blocked, violations_str)
    Detects the common "moderation_blocked" / "rejected by the safety system" cases.
    """
    if not isinstance(err, BadRequestError):
        return (False, "")

    msg = str(err)

    if "moderation_blocked" in msg or "rejected by the safety system" in msg:
        violations = ""
        marker = "safety_violations="
        if marker in msg:
            # Ex: safety_violations=[violence].
            try:
                tail = msg.split(marker, 1)[1]
                # keep up to the closing bracket if present
                if "]" in tail:
                    violations = tail.split("]", 1)[0].strip() + "]"
                else:
                    violations = tail.strip()
            except Exception:
                violations = ""
        return (True, violations or "unknown")

    return (False, "")


def _image_model() -> str:
    return getattr(settings, "openai_image_model", None) or "gpt-image-1"


def _sanitize_image_prompt(
    *,
    title: str,
    section_number: int,
    original_prompt: str,
    violations: str,
) -> str:
    """
    Uses the text model to rewrite the prompt to avoid safety blocks,
    while preserving intent and keeping it cinematic/photorealistic.
    """
    system = (
        "You rewrite cinematic image prompts to be compliant with OpenAI image safety filters.\n"
        "Rules:\n"
        "- Preserve the scene intent and mood.\n"
        "- Remove or soften violence, weapons, blood, injury, assault, fighting, war imagery, intimidation.\n"
        "- Prefer symbolic / non-violent alternatives (tension via lighting, weather, expressions).\n"
        "- Keep photorealistic, cinematic, vertical 9:16.\n"
        "- Output JSON with exactly: {\"image_prompt\": \"...\"}\n"
    )

    user = (
        f"Title: {title}\n"
        f"Section: {section_number}\n"
        f"Blocked for: {violations}\n\n"
        "Original image prompt:\n"
        f"{original_prompt}\n\n"
        "Return a safer prompt."
    )

    raw = chat_json(
        model=settings.openai_text_model,  # e.g. gpt-5.2
        system=system,
        user=user,
        temperature=0.2,
    )

    candidate = (raw or {}).get("image_prompt")
    if not isinstance(candidate, str) or not candidate.strip():
        return (
            "Photorealistic cinematic scene, safe inspirational tone, calm determination, "
            "dramatic lighting, documentary style, vertical 9:16, no text."
        )
    return candidate.strip()


def _ensure_anchor_image(
    client: OpenAI,
    out_dir: Path,
    title: str,
    seed_prompt_hint: str | None = None,
    size: str | None = None,
    overwrite: bool = False,
    max_prompt_rewrites: int = 4,
) -> Path:
    """
    Create a single anchor image used as reference for all section images.
    IMPORTANT: anchor generation can also hit moderation blocks, so it retries too.
    """
    size = size or settings.openai_image_size

    anchor_path = out_dir / "anchor.png"
    if anchor_path.exists() and not overwrite:
        return anchor_path

    console.print("[cyan]Creating anchor reference image...[/cyan]")

    anchor_prompt = (
        VISUAL_BIBLE
        + "\nCreate an anchor reference frame for the main character of this Short.\n"
        + f"Title: {title}\n"
        + (f"Hint: {seed_prompt_hint}\n" if seed_prompt_hint else "")
        + "Single subject, medium shot, neutral background, clear facial features, consistent wardrobe.\n"
        + "Safe, inspirational tone. No violence, no weapons, no blood, no injury.\n"
    )

    used_rewrites = 0
    while True:
        try:
            rsp = client.images.generate(
                model=_image_model(),
                prompt=anchor_prompt,
                n=1,
                size=size,
                quality=settings.openai_image_quality,  # "low" | "medium" | "high"
                output_format="png",
            )

            _save_b64_png(rsp.data[0].b64_json, anchor_path)
            _write_prompt_sidecar(
                anchor_path,
                {
                    "type": "anchor",
                    "rewrites_used": used_rewrites,
                    "final_prompt": anchor_prompt,
                },
            )
            console.print(f"[green]Saved anchor -> {anchor_path}[/green]")
            return anchor_path

        except Exception as e:
            is_blocked, violations = _is_moderation_block(e)
            if is_blocked and used_rewrites < max_prompt_rewrites:
                used_rewrites += 1
                console.print(
                    f"[yellow]Anchor blocked ({violations}). Rewriting prompt "
                    f"(attempt {used_rewrites}/{max_prompt_rewrites})...[/yellow]"
                )
                anchor_prompt = (
                    VISUAL_BIBLE
                    + "\nSAFE anchor reference frame.\n"
                    + f"Title: {title}\n"
                    + "Single subject, medium shot, neutral background.\n"
                    + "No violence, no weapons, no blood, no injury. No text.\n"
                    + "Scene brief:\n"
                    + _sanitize_image_prompt(
                        title=title,
                        section_number=0,
                        original_prompt=anchor_prompt,
                        violations=violations,
                    )
                    + "\n"
                )
                time.sleep(0.4)
                continue
            raise


# ---------- Main ----------

def run(
    script_id: int,
    output_dir: Path | None = None,
    overwrite: bool = False,
    include_prev_frame: bool = True,
    size: str | None = None,
    max_prompt_rewrites: int = 4,
    continue_on_error: bool = True,
) -> None:
    """
    Generate coherent images for all sections of a script.

    Output:
      outputs/images/{script_id}/anchor.png
      outputs/images/{script_id}/1.png, 2.png, ...
    """
    size = size or settings.openai_image_size

    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is missing. Put it in your .env")

    client = _openai_client()

    out_dir = (Path(output_dir) if output_dir else (Path("outputs") / "images" / str(script_id)))
    out_dir.mkdir(parents=True, exist_ok=True)

    with get_session() as session:
        script = session.get(Script, script_id)
        if not script:
            raise ValueError(f"Script id={script_id} not found in DB.")

        sections = list(
            session.scalars(
                select(Section).where(Section.script_id == script_id).order_by(Section.section_number)
            )
        )
        if not sections:
            raise ValueError(f"No sections found for script id={script_id}.")

        seed_hint = sections[0].image_prompt[:240] if sections[0].image_prompt else None

        anchor_path = _ensure_anchor_image(
            client=client,
            out_dir=out_dir,
            title=script.title,
            seed_prompt_hint=seed_hint,
            size=size,
            overwrite=overwrite,
            max_prompt_rewrites=max_prompt_rewrites,
        )

        # Track last successful frame for continuity.
        prev_path: Optional[Path] = None

        # If earlier frames already exist, set prev_path to the latest existing frame,
        # so reruns continue smoothly.
        if not overwrite:
            existing = sorted(out_dir.glob("*.png"))
            numbered = [p for p in existing if p.stem.isdigit()]
            if numbered:
                prev_path = sorted(numbered, key=lambda p: int(p.stem))[-1]

        failures: list[tuple[int, str]] = []

        for s in sections:
            out_path = out_dir / f"{s.section_number}.png"

            # Skip existing unless overwrite
            if out_path.exists() and not overwrite:
                console.print(f"[yellow]Skip existing: {out_path.name}[/yellow]")
                prev_path = out_path
                continue

            console.rule(f"[{s.section_number}/{len(sections)}] Image for script_id={script_id}")

            scene_prompt = s.image_prompt.strip()
            used_rewrites = 0

            while True:
                files = []
                try:
                    files.append(open(anchor_path, "rb"))
                    if include_prev_frame and prev_path and prev_path.exists():
                        files.append(open(prev_path, "rb"))

                    full_prompt = (
                        VISUAL_BIBLE
                        + f"\nYou are creating Scene {s.section_number} of the same Short.\n"
                        + "Keep the SAME main character identity, face, and wardrobe as the reference image(s).\n"
                        + "Avoid violence, weapons, blood, injury, fighting, assault.\n"
                        + "Do NOT add text.\n\n"
                        + f"Scene brief:\n{scene_prompt}\n"
                    )

                    rsp = client.images.edit(
                        model=_image_model(),
                        image=files,
                        prompt=full_prompt,
                        n=1,
                        size=size,
                        quality=settings.openai_image_quality,
                        output_format="png",
                    )

                    _save_b64_png(rsp.data[0].b64_json, out_path)
                    _write_prompt_sidecar(
                        out_path,
                        {
                            "type": "scene",
                            "script_id": script_id,
                            "section_number": s.section_number,
                            "rewrites_used": used_rewrites,
                            "final_scene_prompt": scene_prompt,
                            "final_full_prompt": full_prompt,
                        },
                    )

                    console.print(f"[green]Saved {out_path}[/green]")
                    prev_path = out_path
                    break

                except Exception as e:
                    is_blocked, violations = _is_moderation_block(e)
                    if is_blocked and used_rewrites < max_prompt_rewrites:
                        used_rewrites += 1
                        console.print(
                            f"[yellow]Safety block for section {s.section_number} ({violations}). "
                            f"Rewriting prompt (attempt {used_rewrites}/{max_prompt_rewrites})...[/yellow]"
                        )
                        scene_prompt = _sanitize_image_prompt(
                            title=script.title,
                            section_number=int(s.section_number),
                            original_prompt=scene_prompt,
                            violations=violations,
                        )
                        time.sleep(0.4)
                        continue

                    msg = f"Section {s.section_number} failed: {type(e).__name__}: {e}"
                    console.print(f"[red]{msg}[/red]")
                    failures.append((int(s.section_number), msg))

                    if continue_on_error:
                        break
                    raise

                finally:
                    for f in files:
                        try:
                            f.close()
                        except Exception:
                            pass

        if failures:
            console.print("\n[red]Some sections failed.[/red]")
            for sec, msg in failures:
                console.print(f" - section {sec}: {msg}")
            console.print(
                "\nTip: re-run the same command; it will skip existing images and only retry missing ones.\n"
            )
