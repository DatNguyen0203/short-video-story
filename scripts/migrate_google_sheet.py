#!/usr/bin/env python3
from __future__ import annotations

import argparse
from typing import Any

from google.oauth2 import service_account
from googleapiclient.discovery import build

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


def build_service(credentials_path: str):
    credentials = service_account.Credentials.from_service_account_file(credentials_path, scopes=SCOPES)
    return build("sheets", "v4", credentials=credentials, cache_discovery=False)


def read_values(service, spreadsheet_id: str, range_name: str) -> list[list[str]]:
    result = service.spreadsheets().values().get(spreadsheetId=spreadsheet_id, range=range_name).execute()
    return result.get("values", [])


def write_values(service, spreadsheet_id: str, range_name: str, rows: list[list[Any]]) -> None:
    service.spreadsheets().values().update(
        spreadsheetId=spreadsheet_id,
        range=range_name,
        valueInputOption="RAW",
        body={"values": rows},
    ).execute()


def migrate_queue_sheet(service, spreadsheet_id: str, sheet_name: str, dry_run: bool) -> None:
    values = read_values(service, spreadsheet_id, f"{sheet_name}!A1:ZZ")
    rows = values[1:] if values else []
    existing_headers = values[0] if values else []
    merged_headers = list(existing_headers)
    for header in QUEUE_COLUMNS:
        if header not in merged_headers:
            merged_headers.append(header)

    merged_rows = []
    for row in rows:
        row_map = {header: row[index] if index < len(row) else "" for index, header in enumerate(existing_headers)}
        merged_rows.append([row_map.get(header, "") for header in merged_headers])

    if dry_run:
        print("Would write headers:")
        print(",".join(merged_headers))
        return

    write_values(service, spreadsheet_id, f"{sheet_name}!A1:ZZ", [merged_headers, *merged_rows])
    print(f"Migrated {sheet_name} with {len(merged_headers)} columns.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spreadsheet-id", required=True)
    parser.add_argument("--queue-sheet-name", default="Sheet1")
    parser.add_argument("--credentials", required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    service = build_service(args.credentials)
    migrate_queue_sheet(service, args.spreadsheet_id, args.queue_sheet_name, args.dry_run)


if __name__ == "__main__":
    main()
