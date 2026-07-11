from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any

import requests
from google.oauth2 import service_account
from googleapiclient.discovery import build
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes


logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("ytshorts_telegram_bot")

SCOPES = ["https://www.googleapis.com/auth/spreadsheets"]

QUEUE_COLUMNS = [
    "idea_id",
    "status",
    "content_direction",
    "full_script",
    "title_hint",
    "language",
    "final_title",
    "final_script_text",
    "youtube_description",
    "youtube_tags_json",
    "youtube_hashtags",
    "script_json_url",
    "image_manifest_url",
    "voiceover_url",
    "subtitle_url",
    "rendered_video_url",
    "thumbnail_url",
    "upload_title",
    "upload_description",
    "upload_tags_json",
    "youtube_video_url",
    "youtube_upload_status",
    "error_message",
    "processed_at",
    "telegram_chat_id",
    "retry_stage",
    "cancel_requested",
]


def env_required(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"{name} is required")
    return value


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_allowed_chat_ids() -> set[int]:
    raw = env_required("TELEGRAM_ALLOWED_CHAT_IDS")
    return {int(value.strip()) for value in raw.split(",") if value.strip()}


class SheetStore:
    def __init__(self) -> None:
        credentials = service_account.Credentials.from_service_account_file(
            env_required("GOOGLE_APPLICATION_CREDENTIALS"),
            scopes=SCOPES,
        )
        self.service = build("sheets", "v4", credentials=credentials, cache_discovery=False)
        self.spreadsheet_id = env_required("VIDEO_QUEUE_SPREADSHEET_ID")
        self.sheet_name = os.getenv("VIDEO_QUEUE_SHEET_NAME", "Sheet1")

    def _values(self, range_name: str) -> list[list[str]]:
        result = (
            self.service.spreadsheets()
            .values()
            .get(spreadsheetId=self.spreadsheet_id, range=range_name)
            .execute()
        )
        return result.get("values", [])

    def _update(self, range_name: str, rows: list[list[Any]]) -> None:
        (
            self.service.spreadsheets()
            .values()
            .update(
                spreadsheetId=self.spreadsheet_id,
                range=range_name,
                valueInputOption="RAW",
                body={"values": rows},
            )
            .execute()
        )

    def read_queue(self) -> tuple[list[str], list[dict[str, str]]]:
        values = self._values(f"{self.sheet_name}!A1:ZZ")
        if not values:
            raise RuntimeError("Queue sheet is empty")
        headers = values[0]
        rows: list[dict[str, str]] = []
        for row_number, row_values in enumerate(values[1:], start=2):
            row = {header: row_values[i] if i < len(row_values) else "" for i, header in enumerate(headers)}
            row["_row_number"] = str(row_number)
            rows.append(row)
        return headers, rows

    def get_row(self, idea_id: str) -> tuple[list[str], dict[str, str]]:
        headers, rows = self.read_queue()
        for row in rows:
            if row.get("idea_id", "").strip() == idea_id:
                return headers, row
        raise RuntimeError(f"idea_id {idea_id} not found")

    def update_fields(self, idea_id: str, fields: dict[str, Any]) -> dict[str, str]:
        headers, row = self.get_row(idea_id)
        header_index = {header: idx for idx, header in enumerate(headers)}
        values = [row.get(header, "") for header in headers]
        for key, value in fields.items():
            if key not in header_index:
                raise RuntimeError(f"Queue is missing column {key}")
            values[header_index[key]] = value
        row_number = int(row["_row_number"])
        self._update(f"{self.sheet_name}!A{row_number}:ZZ{row_number}", [values])
        return {header: values[idx] if idx < len(values) else "" for idx, header in enumerate(headers)}


class BotContext:
    def __init__(self) -> None:
        self.allowed_chat_ids = parse_allowed_chat_ids()
        self.store = SheetStore()
        self.start_webhook = os.getenv("N8N_SHORTS_START_WEBHOOK_URL", "").strip()
        self.upload_webhook = os.getenv("N8N_SHORTS_UPLOAD_WEBHOOK_URL", "").strip()

    def ensure_allowed(self, chat_id: int) -> None:
        if chat_id not in self.allowed_chat_ids:
            raise PermissionError("This chat is not allowed to control the bot.")

    def trigger_webhook(self, url: str, payload: dict[str, Any]) -> None:
        if not url:
            raise RuntimeError("Webhook URL is not configured.")
        resp = requests.post(url, json=payload, timeout=30)
        resp.raise_for_status()


@lru_cache(maxsize=1)
def get_ctx() -> BotContext:
    return BotContext()


def _format_status(row: dict[str, str]) -> str:
    lines = [
        f"idea_id: {row.get('idea_id', '')}",
        f"status: {row.get('status', '')}",
    ]
    for key in [
        "final_title",
        "rendered_video_url",
        "subtitle_url",
        "youtube_video_url",
        "youtube_upload_status",
        "error_message",
        "retry_stage",
    ]:
        value = row.get(key, "").strip()
        if value:
            lines.append(f"{key}: {value}")
    return "\n".join(lines)


async def produce(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chat_id = update.effective_chat.id
    bot_ctx = get_ctx()
    bot_ctx.ensure_allowed(chat_id)
    if not context.args:
        await update.message.reply_text("Usage: /produce <idea_id>")
        return
    idea_id = context.args[0].strip()
    row = bot_ctx.store.update_fields(
        idea_id,
        {
            "telegram_chat_id": str(chat_id),
            "cancel_requested": "",
            "error_message": "",
            "processed_at": now_iso(),
        },
    )
    bot_ctx.trigger_webhook(bot_ctx.start_webhook, {"idea_id": idea_id, "chat_id": chat_id})
    await update.message.reply_text(f"Triggered production for {idea_id}\n{_format_status(row)}")


async def status(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chat_id = update.effective_chat.id
    bot_ctx = get_ctx()
    bot_ctx.ensure_allowed(chat_id)
    if not context.args:
        await update.message.reply_text("Usage: /status <idea_id>")
        return
    _, row = bot_ctx.store.get_row(context.args[0].strip())
    await update.message.reply_text(_format_status(row))


async def approve_upload(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chat_id = update.effective_chat.id
    bot_ctx = get_ctx()
    bot_ctx.ensure_allowed(chat_id)
    if not context.args:
        await update.message.reply_text("Usage: /approve_upload <idea_id>")
        return
    idea_id = context.args[0].strip()
    row = bot_ctx.store.update_fields(
        idea_id,
        {
            "status": "upload approved",
            "youtube_upload_status": "approved",
            "processed_at": now_iso(),
        },
    )
    bot_ctx.trigger_webhook(bot_ctx.upload_webhook, {"idea_id": idea_id, "chat_id": chat_id})
    await update.message.reply_text(f"Approved upload for {idea_id}\n{_format_status(row)}")


async def reject_upload(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chat_id = update.effective_chat.id
    bot_ctx = get_ctx()
    bot_ctx.ensure_allowed(chat_id)
    if not context.args:
        await update.message.reply_text("Usage: /reject_upload <idea_id>")
        return
    idea_id = context.args[0].strip()
    row = bot_ctx.store.update_fields(
        idea_id,
        {
            "status": "metadata generated",
            "youtube_upload_status": "rejected",
            "error_message": "Upload rejected from Telegram bot.",
            "processed_at": now_iso(),
        },
    )
    await update.message.reply_text(f"Rejected upload for {idea_id}\n{_format_status(row)}")


async def retry(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chat_id = update.effective_chat.id
    bot_ctx = get_ctx()
    bot_ctx.ensure_allowed(chat_id)
    if not context.args:
        await update.message.reply_text("Usage: /retry <idea_id>")
        return
    idea_id = context.args[0].strip()
    row = bot_ctx.store.update_fields(
        idea_id,
        {
            "cancel_requested": "",
            "error_message": "",
            "processed_at": now_iso(),
        },
    )
    bot_ctx.trigger_webhook(bot_ctx.start_webhook, {"idea_id": idea_id, "chat_id": chat_id, "retry": True})
    await update.message.reply_text(f"Retry triggered for {idea_id}\n{_format_status(row)}")


async def cancel(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chat_id = update.effective_chat.id
    bot_ctx = get_ctx()
    bot_ctx.ensure_allowed(chat_id)
    if not context.args:
        await update.message.reply_text("Usage: /cancel <idea_id>")
        return
    idea_id = context.args[0].strip()
    row = bot_ctx.store.update_fields(
        idea_id,
        {
            "status": "cancelled",
            "cancel_requested": "true",
            "processed_at": now_iso(),
        },
    )
    await update.message.reply_text(f"Cancelled {idea_id}\n{_format_status(row)}")


def main() -> None:
    app = Application.builder().token(env_required("TELEGRAM_BOT_TOKEN")).build()
    app.add_handler(CommandHandler("produce", produce))
    app.add_handler(CommandHandler("status", status))
    app.add_handler(CommandHandler("approve_upload", approve_upload))
    app.add_handler(CommandHandler("reject_upload", reject_upload))
    app.add_handler(CommandHandler("retry", retry))
    app.add_handler(CommandHandler("cancel", cancel))
    app.run_polling()


if __name__ == "__main__":
    main()
