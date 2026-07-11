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

VISUAL_BIBLE = """Cinematic documentary still frame.
Vertical 9:16 composition, photorealistic, consistent subject identity and wardrobe across frames.
Natural skin texture, filmic lighting, subtle film grain, shallow depth of field, realistic props.
No text, no captions, no watermarks, no logos, no modern UI overlays.
Safe, non-violent tone.
"""


def _openai_client() -> OpenAI:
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


def _image_model() -> str:
    return getattr(settings, "openai_image_model", None) or "gpt-image-1"


def _save_b64_png(b64_data: str, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(base64.b64decode(b64_data))


def _write_prompt_sidecar(out_path: Path, payload: dict) -> None:
    out_path.with_suffix(".prompt.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _is_moderation_block(err: Exception) -> tuple[bool, str]:
    if not isinstance(err, BadRequestError):
        return (False, "")
    msg = str(err)
    if "moderation_blocked" in msg or "rejected by the safety system" in msg:
        violations = "unknown"
        marker = "safety_violations="
        if marker in msg:
            violations = msg.split(marker, 1)[1].split("]", 1)[0].strip()
            if not violations.endswith("]"):
                violations += "]"
        return (True, violations)
    return (False, "")


def _sanitize_prompt(*, title: str, label: str, original: str, violations: str) -> str:
    system = (
        "Rewrite image prompts to pass OpenAI image safety.\n"
        "Rules:\n"
        "- Preserve intent and mood.\n"
        "- Remove/soften violence, weapons, blood, injury, fighting, war imagery.\n"
        "- Prefer symbolic tension (lighting, weather, expressions).\n"
        "- Photorealistic, cinematic, vertical 9:16.\n"
        "- Output JSON exactly: {\"image_prompt\": \"...\"}\n"
    )
    user = (
        f"Title: {title}\n"
        f"Label: {label}\n"
        f"Blocked for: {violations}\n\n"
        f"Original:\n{original}\n"
    )
    raw = chat_json(model=settings.openai_text_model, system=system, user=user, temperature=0.2)
    s = (raw or {}).get("image_prompt")
    if not isinstance(s, str) or not s.strip():
        return "Photorealistic cinematic documentary still, calm, safe, non-violent, vertical 9:16, no text."
    return s.strip()


def _load_scenes(long_dir: Path, script_id: int) -> dict:
    p = long_dir / str(script_id) / "scenes.json"
    if not p.exists():
        raise RuntimeError(f"Missing scenes.json: {p}. Run lf-sceneplan first.")
    return json.loads(p.read_text(encoding="utf-8"))


def _scene_brief(script: Script, secs: list[Section], scene_number: int) -> str:
    bullets: list[str] = []
    for s in secs:
        if s.image_prompt:
            bullets.append(f"- {s.image_prompt.strip()}")
        if len(bullets) >= 6:
            break
    beats = "\n".join(bullets) if bullets else "- Calm documentary moment consistent with the story."

    return (
        f"Long-form illustration for ~45 seconds.\n"
        f"Scene #{scene_number}\n"
        f"Key beats (summarized):\n{beats}\n"
        f"One cohesive moment. Clear subject. Strong composition. Safe, non-violent."
    )


def _ensure_long_anchor(
    *,
    client: OpenAI,
    long_script_dir: Path,
    title: str,
    hint: str | None,
    size: str,
    overwrite: bool,
    max_rewrites: int,
) -> Path:
    """
    Creates outputs/longform/{script_id}/anchor.png
    """
    anchor_path = long_script_dir / "anchor.png"
    if anchor_path.exists() and not overwrite:
        return anchor_path

    console.print("[cyan]Creating LONG-FORM anchor reference image...[/cyan]")

    seed = (
        VISUAL_BIBLE
        + "\nCreate an anchor reference frame for the MAIN CHARACTER of this long video.\n"
        + f"Title: {title}\n"
        + (f"Hint: {hint}\n" if hint else "")
        + "Single subject, medium shot, neutral background, clear facial features, consistent wardrobe.\n"
        + "Safe, inspirational tone. No violence.\n"
    )

    used = 0
    current = seed
    while True:
        try:
            rsp = client.images.generate(
                model=_image_model(),
                prompt=current,
                n=1,
                size=size,
                quality=settings.openai_image_quality,  # low|medium|high
                output_format="png",
            )
            _save_b64_png(rsp.data[0].b64_json, anchor_path)
            _write_prompt_sidecar(anchor_path, {"kind": "long_anchor", "title": title, "prompt": current})
            console.print(f"[green]Saved[/green] {anchor_path}")
            return anchor_path
        except Exception as e:
            is_blocked, violations = _is_moderation_block(e)
            if is_blocked and used < max_rewrites:
                used += 1
                console.print(f"[yellow]Anchor blocked ({violations}). Rewrite {used}/{max_rewrites}...[/yellow]")
                current = _sanitize_prompt(title=title, label="anchor", original=current, violations=violations)
                time.sleep(0.4)
                continue
            raise


def run(
    script_id: int,
    overwrite: bool = False,
    include_prev_frame: bool = True,
    size: str | None = None,
    max_prompt_rewrites: int = 4,
    continue_on_error: bool = True,
) -> None:
    """
    Generate long-form scene images with their own anchor:

      outputs/longform/{script_id}/anchor.png
      outputs/longform/{script_id}/images/01.png, 02.png, ...

    Requires:
      outputs/longform/{script_id}/scenes.json (run lf-sceneplan first)
    """
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is missing. Put it in your .env")

    size = size or settings.openai_image_size

    client = _openai_client()

    long_dir = Path("outputs") / "longform"
    long_script_dir = long_dir / str(script_id)
    images_dir = long_script_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    scenes_doc = _load_scenes(long_dir, script_id)
    scenes = scenes_doc.get("scenes", [])
    if not scenes:
        raise RuntimeError("scenes.json has no scenes.")

    with get_session() as session:
        script = session.get(Script, script_id)
        if not script:
            raise ValueError(f"Script id={script_id} not found in DB.")

        all_sections = list(
            session.scalars(
                select(Section).where(Section.script_id == script_id).order_by(Section.section_number)
            )
        )
        sec_by_num = {int(s.section_number): s for s in all_sections}

    # hint for anchor: first section prompt snippet
    hint = None
    if all_sections and all_sections[0].image_prompt:
        hint = all_sections[0].image_prompt[:240]

    anchor_path = _ensure_long_anchor(
        client=client,
        long_script_dir=long_script_dir,
        title=script.title,
        hint=hint,
        size=size,
        overwrite=overwrite,
        max_rewrites=max_prompt_rewrites,
    )

    prev_path: Optional[Path] = None
    if not overwrite:
        existing = sorted(images_dir.glob("*.png"))
        numbered = [p for p in existing if p.stem.isdigit()]
        if numbered:
            prev_path = sorted(numbered, key=lambda p: int(p.stem))[-1]

    failures: list[tuple[int, str]] = []

    console.rule(f"Generating LONG-FORM images for script_id={script_id} ({len(scenes)} scenes)")

    for sc in scenes:
        scene_number = int(sc["scene_number"])
        start_sec = int(sc["start_section"])
        end_sec = int(sc["end_section"])

        out_path = images_dir / f"{scene_number:02d}.png"
        if out_path.exists() and not overwrite:
            console.print(f"[yellow]Skip existing[/yellow]: {out_path.name}")
            prev_path = out_path
            continue

        secs: list[Section] = []
        for n in range(start_sec, end_sec + 1):
            if n in sec_by_num:
                secs.append(sec_by_num[n])

        brief = _scene_brief(script, secs, scene_number)
        current_brief = brief
        used_rewrites = 0

        while True:
            files = []
            try:
                files.append(open(anchor_path, "rb"))
                if include_prev_frame and prev_path and prev_path.exists():
                    files.append(open(prev_path, "rb"))

                prompt = (
                    VISUAL_BIBLE
                    + f"\nYou are creating LONG-FORM Scene {scene_number}.\n"
                    + "Keep SAME main character identity, face, and wardrobe as reference image(s).\n"
                    + "Avoid violence, weapons, blood, injury, fighting, assault.\n"
                    + "No text.\n\n"
                    + f"Scene brief:\n{current_brief}\n"
                )

                rsp = client.images.edit(
                    model=_image_model(),
                    image=files,
                    prompt=prompt,
                    n=1,
                    size=size,
                    quality=settings.openai_image_quality,  # low|medium|high
                    output_format="png",
                )

                _save_b64_png(rsp.data[0].b64_json, out_path)
                _write_prompt_sidecar(
                    out_path,
                    {
                        "script_id": script_id,
                        "scene_number": scene_number,
                        "start_section": start_sec,
                        "end_section": end_sec,
                        "rewrites_used": used_rewrites,
                        "final_scene_brief": current_brief,
                        "final_full_prompt": prompt,
                        "anchor": str(anchor_path.name),
                    },
                )
                console.print(f"[green]Saved[/green] {out_path}")
                prev_path = out_path
                break

            except Exception as e:
                is_blocked, violations = _is_moderation_block(e)
                if is_blocked and used_rewrites < max_prompt_rewrites:
                    used_rewrites += 1
                    console.print(
                        f"[yellow]Safety block scene {scene_number} ({violations}). "
                        f"Rewrite {used_rewrites}/{max_prompt_rewrites}...[/yellow]"
                    )
                    current_brief = _sanitize_prompt(
                        title=script.title,
                        label=f"scene {scene_number}",
                        original=current_brief,
                        violations=violations,
                    )
                    time.sleep(0.4)
                    continue

                msg = f"Scene {scene_number} failed: {type(e).__name__}: {e}"
                console.print(f"[red]{msg}[/red]")
                failures.append((scene_number, msg))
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
        console.print("\n[red]Some scenes failed.[/red]")
        for n, msg in failures:
            console.print(f" - scene {n}: {msg}")
        console.print("\nTip: re-run; it will skip existing and only retry missing.\n")
