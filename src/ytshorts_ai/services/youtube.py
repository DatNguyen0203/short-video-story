from __future__ import annotations

from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

from ytshorts_ai.config import settings

YOUTUBE_SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]


def _load_credentials() -> Credentials:
    token_path = Path(settings.youtube_oauth_token_file).expanduser()
    creds = None
    if token_path.exists():
        creds = Credentials.from_authorized_user_file(str(token_path), YOUTUBE_SCOPES)

    if creds and creds.expired and creds.refresh_token:
        creds.refresh(Request())
        token_path.parent.mkdir(parents=True, exist_ok=True)
        token_path.write_text(creds.to_json(), encoding="utf-8")
        return creds

    if creds and creds.valid:
        return creds

    client_secret_path = Path(settings.youtube_client_secrets_file).expanduser()
    if not client_secret_path.exists():
        raise RuntimeError(
            "Missing YouTube OAuth credentials. Set YOUTUBE_CLIENT_SECRETS_FILE and complete OAuth bootstrap."
        )

    flow = InstalledAppFlow.from_client_secrets_file(str(client_secret_path), YOUTUBE_SCOPES)
    creds = flow.run_local_server(port=0)
    token_path.parent.mkdir(parents=True, exist_ok=True)
    token_path.write_text(creds.to_json(), encoding="utf-8")
    return creds


def upload_video(
    *,
    video_path: Path,
    title: str,
    description: str,
    tags: list[str],
    thumbnail_path: Path | None = None,
) -> dict[str, str]:
    creds = _load_credentials()
    service = build("youtube", "v3", credentials=creds, cache_discovery=False)

    body = {
        "snippet": {
            "title": title,
            "description": description,
            "tags": tags,
            "categoryId": settings.youtube_category_id,
        },
        "status": {
            "privacyStatus": settings.youtube_privacy_status,
        },
    }

    request = service.videos().insert(
        part="snippet,status",
        body=body,
        media_body=MediaFileUpload(str(video_path), resumable=True),
    )
    response = request.execute()
    video_id = response["id"]

    if thumbnail_path and thumbnail_path.exists():
        service.thumbnails().set(videoId=video_id, media_body=MediaFileUpload(str(thumbnail_path))).execute()

    return {
        "provider": "youtube",
        "video_id": video_id,
        "video_url": f"https://www.youtube.com/watch?v={video_id}",
        "upload_status": settings.youtube_privacy_status,
    }
