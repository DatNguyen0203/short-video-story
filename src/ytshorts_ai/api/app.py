from __future__ import annotations

from fastapi import FastAPI, HTTPException

from ytshorts_ai.api.models import GenerateScriptPackageRequest, IdeaRequest, RenderVideoRequest, UploadYoutubeRequest
from ytshorts_ai.services.factory import (
    FactoryError,
    generate_images_for_idea,
    generate_script_package_for_idea,
    generate_voiceover_for_idea,
    generate_youtube_metadata_for_idea,
    render_video_for_idea,
    upload_youtube_for_idea,
)

app = FastAPI(title="ytshorts-ai factory API", version="0.2.0")


def _wrap_factory_error(exc: FactoryError) -> HTTPException:
    return HTTPException(status_code=400, detail=str(exc))


@app.get("/health")
def health() -> dict[str, bool]:
    return {"ok": True}


@app.post("/generate-script-package")
def generate_script_package(req: GenerateScriptPackageRequest) -> dict:
    try:
        return generate_script_package_for_idea(
            idea_id=req.idea_id,
            content_direction=req.content_direction,
            full_script=req.full_script,
            title_hint=req.title_hint,
            language=req.language,
        )
    except FactoryError as exc:
        raise _wrap_factory_error(exc) from exc


@app.post("/generate-images")
def generate_images(req: IdeaRequest) -> dict:
    try:
        return generate_images_for_idea(idea_id=req.idea_id, overwrite=req.overwrite)
    except FactoryError as exc:
        raise _wrap_factory_error(exc) from exc


@app.post("/generate-voiceover")
def generate_voiceover(req: IdeaRequest) -> dict:
    try:
        return generate_voiceover_for_idea(idea_id=req.idea_id, overwrite=req.overwrite)
    except FactoryError as exc:
        raise _wrap_factory_error(exc) from exc


@app.post("/render-video")
def render_video(req: RenderVideoRequest) -> dict:
    try:
        return render_video_for_idea(
            idea_id=req.idea_id,
            overwrite=req.overwrite,
            burn_plain_subtitles=req.burn_plain_subtitles,
        )
    except FactoryError as exc:
        raise _wrap_factory_error(exc) from exc


@app.post("/generate-youtube-metadata")
def generate_youtube_metadata(req: IdeaRequest) -> dict:
    try:
        return generate_youtube_metadata_for_idea(idea_id=req.idea_id)
    except FactoryError as exc:
        raise _wrap_factory_error(exc) from exc


@app.post("/upload-youtube")
def upload_youtube(req: UploadYoutubeRequest) -> dict:
    try:
        return upload_youtube_for_idea(
            idea_id=req.idea_id,
            title=req.upload_title,
            description=req.upload_description,
            tags=req.upload_tags_json or None,
        )
    except FactoryError as exc:
        raise _wrap_factory_error(exc) from exc
