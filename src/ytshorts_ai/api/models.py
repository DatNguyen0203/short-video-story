from __future__ import annotations

from pydantic import BaseModel, Field


class GenerateScriptPackageRequest(BaseModel):
    idea_id: str
    title_hint: str
    content_direction: str | None = None
    full_script: str | None = None
    language: str = "en"


class IdeaRequest(BaseModel):
    idea_id: str
    overwrite: bool = False


class RenderVideoRequest(BaseModel):
    idea_id: str
    overwrite: bool = False
    burn_plain_subtitles: bool = True


class UploadYoutubeRequest(BaseModel):
    idea_id: str
    upload_title: str | None = None
    upload_description: str | None = None
    upload_tags_json: list[str] = Field(default_factory=list)
