from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select

from ytshorts_ai.config import settings
from ytshorts_ai.db import get_session
from ytshorts_ai.llm.openai_client import chat_json
from ytshorts_ai.llm.prompts import SCRIPTGEN_SYSTEM_PROMPT, scriptgen_user_prompt
from ytshorts_ai.models import Script, Section
from ytshorts_ai.modules import imagegen, scriptgen, videogen, vogen
from ytshorts_ai.services.artifacts import artifact_path, upload_artifact, write_json_artifact
from ytshorts_ai.services.subtitles import build_section_subtitle_entries, burn_subtitles, write_srt
from ytshorts_ai.services.youtube import upload_video


class FactoryError(RuntimeError):
    pass


class ScriptPackage(BaseModel):
    idea_id: str
    script_id: int
    intake_mode: str
    language: str = "en"
    title_hint: str
    content_direction: str = ""
    final_title: str
    final_script_text: str
    youtube_description: str
    youtube_hashtags: list[str] = Field(default_factory=list)
    youtube_tags: list[str] = Field(default_factory=list)
    sections: list[dict[str, Any]]


@dataclass(frozen=True)
class FactoryIdeaContext:
    idea_id: str
    local_root: Path

    def file(self, *parts: str) -> Path:
        return artifact_path(self.idea_id, *parts)


def _idea_context(idea_id: str) -> FactoryIdeaContext:
    root = artifact_path(idea_id)
    return FactoryIdeaContext(idea_id=idea_id, local_root=root)


def _split_full_script(full_script: str) -> list[str]:
    chunks: list[str] = []
    buf: list[str] = []
    sentence_limit = 2
    for raw in full_script.replace("\r", "\n").splitlines():
        line = raw.strip()
        if not line:
            if buf:
                chunks.append(" ".join(buf).strip())
                buf = []
            continue
        buf.append(line)
        sentences = sum(line.count(mark) for mark in [".", "!", "?"])
        if sentences >= sentence_limit or len(" ".join(buf)) >= 260:
            chunks.append(" ".join(buf).strip())
            buf = []
    if buf:
        chunks.append(" ".join(buf).strip())
    return [chunk for chunk in chunks if chunk]


def _generate_pack_from_full_script(idea_id: str, title_hint: str, full_script: str, language: str) -> dict[str, Any]:
    prompt = f"""
You are packaging a short-form story video for still-image production.

Input title hint: {title_hint}
Language: {language}
Narration:
{full_script}

Return strict JSON with:
{{
  "final_title": "...",
  "sections": [
    {{"section_number": 1, "vo_line": "...", "image_prompt": "..."}}
  ],
  "youtube": {{
    "description": "...",
    "hashtags": ["#a"],
    "tags": ["a"]
  }}
}}

Rules:
- Keep section count appropriate for a short video.
- Each vo_line should be a clean narration beat.
- Each image prompt should be cinematic, photorealistic, vertical 9:16, and aligned to the narration.
- Return only valid JSON.
""".strip()
    raw = chat_json(model=settings.openai_text_model, system=SCRIPTGEN_SYSTEM_PROMPT, user=prompt, temperature=0.4)
    raw["language"] = language
    return raw


def _store_script_package(idea_id: str, title: str, guidelines: str, raw: dict[str, Any], intake_mode: str) -> ScriptPackage:
    out = scriptgen.ScriptGenOut.model_validate(raw)
    out = scriptgen._validate_postprocess(out)

    with get_session() as session:
        script_row = scriptgen._store_script(session, title, guidelines, out, raw)
        sections = [
            {
                "section_number": sec.section_number,
                "vo_line": sec.vo_line,
                "image_prompt": sec.image_prompt,
            }
            for sec in out.sections
        ]
        package = ScriptPackage(
            idea_id=idea_id,
            script_id=script_row.id,
            intake_mode=intake_mode,
            language=out.language,
            title_hint=title,
            content_direction=guidelines,
            final_title=(raw.get("final_title") or title).strip(),
            final_script_text=" ".join(sec["vo_line"] for sec in sections).strip(),
            youtube_description=out.youtube.description,
            youtube_hashtags=out.youtube.hashtags,
            youtube_tags=out.youtube.tags,
            sections=sections,
        )
        return package


def load_script_package(idea_id: str) -> ScriptPackage:
    path = artifact_path(idea_id, "script_package.json")
    if not path.exists():
        raise FactoryError(f"Missing script package for idea_id={idea_id}")
    return ScriptPackage.model_validate_json(path.read_text(encoding="utf-8"))


def _write_script_package(package: ScriptPackage) -> dict[str, Any]:
    path = artifact_path(package.idea_id, "script_package.json")
    path.write_text(package.model_dump_json(indent=2), encoding="utf-8")
    url = upload_artifact(package.idea_id, path)
    return {"path": str(path), "url": url}


def generate_script_package_for_idea(
    *,
    idea_id: str,
    content_direction: str | None,
    full_script: str | None,
    title_hint: str,
    language: str = "en",
) -> dict[str, Any]:
    if not title_hint.strip():
        raise FactoryError("title_hint is required")
    if not (content_direction or full_script):
        raise FactoryError("Either content_direction or full_script is required")

    if full_script and full_script.strip():
        raw = _generate_pack_from_full_script(idea_id, title_hint.strip(), full_script.strip(), language)
        package = _store_script_package(idea_id, title_hint.strip(), content_direction or full_script.strip(), raw, "full_script")
        package = package.model_copy(update={"final_script_text": full_script.strip()})
    else:
        raw = chat_json(
            model=settings.openai_text_model,
            system=SCRIPTGEN_SYSTEM_PROMPT,
            user=scriptgen_user_prompt(title_hint.strip(), (content_direction or "").strip()),
            temperature=0.4,
        )
        package = _store_script_package(idea_id, title_hint.strip(), (content_direction or "").strip(), raw, "content_direction")

    artifact = _write_script_package(package)
    return {
        "idea_id": package.idea_id,
        "script_id": package.script_id,
        "final_title": package.final_title,
        "final_script_text": package.final_script_text,
        "youtube_description": package.youtube_description,
        "youtube_hashtags": package.youtube_hashtags,
        "youtube_tags": package.youtube_tags,
        "sections": package.sections,
        "script_json_url": artifact["url"],
    }


def generate_images_for_idea(*, idea_id: str, overwrite: bool = False) -> dict[str, Any]:
    package = load_script_package(idea_id)
    imagegen.run(script_id=package.script_id, overwrite=overwrite)

    images_dir = Path(settings.output_images_dir).expanduser().resolve() / str(package.script_id)
    image_urls: dict[str, str] = {}
    for path in sorted(images_dir.glob("*.png")):
        image_urls[path.name] = upload_artifact(idea_id, path)

    manifest = {
        "idea_id": idea_id,
        "script_id": package.script_id,
        "images": image_urls,
    }
    manifest_path = write_json_artifact(idea_id, "image_manifest.json", manifest)
    return {
        "idea_id": idea_id,
        "script_id": package.script_id,
        "image_manifest_url": upload_artifact(idea_id, manifest_path),
        "images": image_urls,
    }


def generate_voiceover_for_idea(*, idea_id: str, overwrite: bool = False, style: str | None = None) -> dict[str, Any]:
    package = load_script_package(idea_id)
    vogen.run(script_id=package.script_id, overwrite=overwrite, style=style)
    vo_root = Path(settings.output_vo_dir).expanduser().resolve() / str(package.script_id)
    voiceover_path = vo_root / "voiceover.wav"
    manifest_path = vo_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["idea_id"] = idea_id
    uploaded_voiceover = upload_artifact(idea_id, voiceover_path)
    uploaded_manifest = upload_artifact(idea_id, manifest_path)
    write_json_artifact(idea_id, "voiceover_manifest.snapshot.json", manifest)
    return {
        "idea_id": idea_id,
        "script_id": package.script_id,
        "voiceover_url": uploaded_voiceover,
        "voiceover_manifest_url": uploaded_manifest,
        "sections": manifest["sections"],
        "duration_sec": manifest["total_duration_sec"],
    }


def _load_voiceover_manifest(idea_id: str, script_id: int) -> dict[str, Any]:
    manifest_path = Path(settings.output_vo_dir).expanduser().resolve() / str(script_id) / "manifest.json"
    if not manifest_path.exists():
        raise FactoryError(f"Missing voiceover manifest for idea_id={idea_id}")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def render_video_for_idea(*, idea_id: str, overwrite: bool = False, burn_plain_subtitles: bool = True) -> dict[str, Any]:
    package = load_script_package(idea_id)
    manifest = _load_voiceover_manifest(idea_id, package.script_id)

    uncaptioned_path = artifact_path(idea_id, "renders", "uncaptioned.mp4")
    videogen.run(script_id=package.script_id, out_path=uncaptioned_path, overwrite=overwrite)

    subtitle_entries = build_section_subtitle_entries(
        [
            {
                "text": sec["vo_line"],
                "duration_sec": item["duration_sec"],
            }
            for sec, item in zip(package.sections, manifest["sections"], strict=False)
        ]
    )
    subtitle_path = artifact_path(idea_id, "renders", "subtitles.srt")
    write_srt(subtitle_path, subtitle_entries)

    final_path = artifact_path(idea_id, "renders", "final_burned.mp4")
    if burn_plain_subtitles:
        burn_subtitles(uncaptioned_path, subtitle_path, final_path)
    else:
        final_path = uncaptioned_path

    images_dir = Path(settings.output_images_dir).expanduser().resolve() / str(package.script_id)
    thumbnail_source = images_dir / "1.png"
    if not thumbnail_source.exists():
        thumbnail_source = images_dir / "anchor.png"
    thumbnail_path = artifact_path(idea_id, "thumbnail.png")
    if thumbnail_source.exists():
        shutil.copyfile(thumbnail_source, thumbnail_path)

    render_manifest = {
        "idea_id": idea_id,
        "script_id": package.script_id,
        "duration_sec": manifest["total_duration_sec"],
        "burned_subtitles": burn_plain_subtitles,
        "subtitle_path": str(subtitle_path),
        "video_path": str(final_path),
        "thumbnail_path": str(thumbnail_path) if thumbnail_source.exists() else "",
    }
    render_manifest_path = write_json_artifact(idea_id, "render_manifest.json", render_manifest)
    return {
        "idea_id": idea_id,
        "script_id": package.script_id,
        "rendered_video_url": upload_artifact(idea_id, final_path),
        "subtitle_url": upload_artifact(idea_id, subtitle_path),
        "thumbnail_url": upload_artifact(idea_id, thumbnail_path) if thumbnail_source.exists() else "",
        "artifact_manifest_url": upload_artifact(idea_id, render_manifest_path),
        "duration_sec": manifest["total_duration_sec"],
    }


def generate_youtube_metadata_for_idea(*, idea_id: str) -> dict[str, Any]:
    package = load_script_package(idea_id)
    upload_title = package.final_title
    upload_description = package.youtube_description.strip()
    tags = package.youtube_tags
    metadata = {
        "idea_id": idea_id,
        "provider": "youtube",
        "upload_title": upload_title,
        "upload_description": upload_description,
        "upload_tags_json": tags,
        "youtube_hashtags": package.youtube_hashtags,
    }
    metadata_path = write_json_artifact(idea_id, "youtube_metadata.json", metadata)
    return {
        **metadata,
        "metadata_url": upload_artifact(idea_id, metadata_path),
    }


def upload_youtube_for_idea(*, idea_id: str, title: str | None = None, description: str | None = None, tags: list[str] | None = None) -> dict[str, Any]:
    package = load_script_package(idea_id)
    rendered_path = artifact_path(idea_id, "renders", "final_burned.mp4")
    if not rendered_path.exists():
        raise FactoryError("Missing rendered video. Run render first.")

    thumbnail_path = artifact_path(idea_id, "thumbnail.png")
    result = upload_video(
        video_path=rendered_path,
        title=title or package.final_title,
        description=description or package.youtube_description,
        tags=tags or package.youtube_tags,
        thumbnail_path=thumbnail_path if thumbnail_path.exists() else None,
    )
    result["idea_id"] = idea_id
    result_path = write_json_artifact(idea_id, "youtube_upload_result.json", result)
    result["upload_result_url"] = upload_artifact(idea_id, result_path)
    return result
