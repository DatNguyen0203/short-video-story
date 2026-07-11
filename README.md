# ytshorts-ai

Short-form video factory for story-driven YouTube Shorts:

- OpenAI script/package generation
- `gpt-image-2` still-image generation with anchor-image consistency
- Gemini TTS voiceover generation
- FFmpeg video rendering with simple burned subtitles
- FastAPI backend for n8n orchestration
- Telegram bot for queue control
- Google Sheets queue as the operator-facing source of truth
- Cloudflare R2 artifact archiving
- YouTube upload endpoint for approved renders

## Project layout

- `src/ytshorts_ai`: core Python package, API, render pipeline, artifact helpers
- `telegram_bot`: dedicated Telegram control bot for this short-form factory
- `scripts/migrate_google_sheet.py`: queue-sheet migration utility
- `workflows/`: importable n8n workflow skeletons
- `docker-compose.shorts.yml`: separate cloud stack for this factory

## Setup

```bash
cd ytshorts-ai
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
cp .env.example .env
python -m ytshorts_ai init-db
```

Fill in `.env` with OpenAI, Gemini, Google Sheets, Telegram, Cloudflare R2, and YouTube OAuth settings.

## Local API

```bash
ytshorts-ai serve-api
```

Available endpoints:

- `POST /generate-script-package`
- `POST /generate-images`
- `POST /generate-voiceover`
- `POST /render-video`
- `POST /generate-youtube-metadata`
- `POST /upload-youtube`
- `GET /health`

## Queue model

Each Google Sheet row is identified by `idea_id` and can use one of two intake modes:

- `content_direction`: sketch or topic only, script is generated
- `full_script`: narration supplied, script writing is skipped and the text is sectioned into beats

The main queue fields are:

- `idea_id`, `status`, `content_direction`, `full_script`, `title_hint`, `language`
- `final_title`, `final_script_text`, `youtube_description`, `youtube_tags_json`, `youtube_hashtags`
- `script_json_url`, `image_manifest_url`, `voiceover_url`, `subtitle_url`, `rendered_video_url`, `thumbnail_url`
- `upload_title`, `upload_description`, `upload_tags_json`, `youtube_video_url`, `youtube_upload_status`
- `error_message`, `processed_at`, `telegram_chat_id`, `retry_stage`, `cancel_requested`

## Telegram bot

Commands:

- `/produce <idea_id>`
- `/status <idea_id>`
- `/approve_upload <idea_id>`
- `/reject_upload <idea_id>`
- `/retry <idea_id>`
- `/cancel <idea_id>`

The bot updates the sheet and triggers n8n webhooks defined in `.env`.

## Cloud deployment

Use the dedicated stack:

```bash
docker compose --env-file .env -f docker-compose.shorts.yml up -d --build
```

This stack is intentionally separate from the long-form `n8n-youtube-longform` services.
