from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Load .env if present
load_dotenv()


def _env(key: str, default: str | None = None) -> str | None:
    v = os.getenv(key)
    if v is None or v == "":
        return default
    return v


@dataclass(frozen=True)
class Settings:
    # Storage
    database_url: str = _env("DATABASE_URL", "sqlite:///data/ytshorts.db") or "sqlite:///data/ytshorts.db"
    output_images_dir: str = _env("OUTPUT_IMAGES_DIR", "outputs/images") or "outputs/images"
    output_vo_dir: str = _env("OUTPUT_VO_DIR", "outputs/vo") or "outputs/vo"
    output_videos_dir: str = _env("OUTPUT_VIDEOS_DIR", "outputs/videos") or "outputs/videos"
    factory_root_dir: str = _env("FACTORY_ROOT_DIR", "outputs/factory") or "outputs/factory"

    # OpenAI
    openai_api_key: str = _env("OPENAI_API_KEY", "") or ""
    openai_base_url: str | None = _env("OPENAI_BASE_URL", None)
    openai_text_model: str = _env("OPENAI_TEXT_MODEL", "gpt-5.2") or "gpt-5.2"
    openai_image_model: str = _env("OPENAI_IMAGE_MODEL", "gpt-image-2") or "gpt-image-2"
    openai_image_size: str = _env("OPENAI_IMAGE_SIZE", "1024x1536") or "1024x1536"
    openai_image_format: str = _env("OPENAI_IMAGE_FORMAT", "png") or "png"
    openai_image_quality: str = _env("OPENAI_IMAGE_QUALITY", "medium") or "medium"

    # Gemini TTS
    gemini_api_key: str = _env("GEMINI_API_KEY", "") or ""
    gemini_tts_model: str = _env("GEMINI_TTS_MODEL", "gemini-2.5-pro-preview-tts") or "gemini-2.5-pro-preview-tts"
    gemini_tts_voice: str = _env("GEMINI_TTS_VOICE", "Kore") or "Kore"
    gemini_tts_sample_rate: int = int(_env("GEMINI_TTS_SAMPLE_RATE", "24000") or "24000")

    # API / queue
    api_host: str = _env("API_HOST", "0.0.0.0") or "0.0.0.0"
    api_port: int = int(_env("API_PORT", "8001") or "8001")
    queue_sheet_name: str = _env("VIDEO_QUEUE_SHEET_NAME", "Sheet1") or "Sheet1"
    google_application_credentials: str = _env("GOOGLE_APPLICATION_CREDENTIALS", "") or ""
    video_queue_spreadsheet_id: str = _env("VIDEO_QUEUE_SPREADSHEET_ID", "") or ""

    # Cloudflare R2
    cloudflare_account_id: str = _env("CLOUDFLARE_ACCOUNT_ID", "") or ""
    cloudflare_r2_access_key_id: str = _env("CLOUDFLARE_R2_ACCESS_KEY_ID", "") or ""
    cloudflare_r2_secret_access_key: str = _env("CLOUDFLARE_R2_SECRET_ACCESS_KEY", "") or ""
    cloudflare_r2_bucket_name: str = _env("CLOUDFLARE_R2_BUCKET_NAME", "") or ""
    cloudflare_public_base_url: str = _env("CLOUDFLARE_PUBLIC_BASE_URL", "") or ""

    # Telegram bot
    telegram_bot_token: str = _env("TELEGRAM_BOT_TOKEN", "") or ""
    telegram_allowed_chat_ids: str = _env("TELEGRAM_ALLOWED_CHAT_IDS", "") or ""
    telegram_progress_poll_seconds: int = int(_env("TELEGRAM_PROGRESS_POLL_SECONDS", "45") or "45")

    # YouTube upload
    youtube_client_secrets_file: str = _env("YOUTUBE_CLIENT_SECRETS_FILE", "") or ""
    youtube_oauth_token_file: str = _env("YOUTUBE_OAUTH_TOKEN_FILE", "secrets/youtube-oauth-token.json") or "secrets/youtube-oauth-token.json"
    youtube_privacy_status: str = _env("YOUTUBE_PRIVACY_STATUS", "private") or "private"
    youtube_category_id: str = _env("YOUTUBE_CATEGORY_ID", "27") or "27"

    # Subtitles
    render_subtitles_font: str = _env("RENDER_SUBTITLES_FONT", "DejaVu Sans") or "DejaVu Sans"
    render_subtitles_font_size: int = int(_env("RENDER_SUBTITLES_FONT_SIZE", "18") or "18")
    render_subtitles_outline: int = int(_env("RENDER_SUBTITLES_OUTLINE", "2") or "2")
    render_subtitles_margin_v: int = int(_env("RENDER_SUBTITLES_MARGIN_V", "180") or "180")
    render_subtitles_alignment: int = int(_env("RENDER_SUBTITLES_ALIGNMENT", "2") or "2")

    def factory_root_path(self) -> Path:
        return Path(self.factory_root_dir).expanduser().resolve()


settings = Settings()
