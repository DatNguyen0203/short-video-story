from __future__ import annotations

import math
import subprocess
from pathlib import Path

from ytshorts_ai.config import settings


def format_srt_timestamp(seconds: float) -> str:
    millis = max(0, int(round(seconds * 1000)))
    hours, millis = divmod(millis, 3_600_000)
    minutes, millis = divmod(millis, 60_000)
    secs, millis = divmod(millis, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def build_srt(entries: list[dict[str, object]]) -> str:
    blocks: list[str] = []
    for index, entry in enumerate(entries, start=1):
        blocks.append(
            "\n".join(
                [
                    str(index),
                    f"{format_srt_timestamp(float(entry['start']))} --> {format_srt_timestamp(float(entry['end']))}",
                    str(entry["text"]).strip(),
                ]
            )
        )
    return "\n\n".join(blocks) + "\n"


def build_section_subtitle_entries(sections: list[dict[str, object]]) -> list[dict[str, object]]:
    entries: list[dict[str, object]] = []
    cursor = 0.0
    for section in sections:
        duration = max(float(section["duration_sec"]), 0.2)
        start = cursor
        end = cursor + duration
        cursor = end
        entries.append(
            {
                "start": start,
                "end": end,
                "text": str(section["text"]).strip(),
            }
        )
    return entries


def write_srt(path: Path, entries: list[dict[str, object]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_srt(entries), encoding="utf-8")
    return path


def burn_subtitles(input_video: Path, subtitle_path: Path, output_video: Path) -> Path:
    output_video.parent.mkdir(parents=True, exist_ok=True)
    escaped_sub = str(subtitle_path).replace("\\", "\\\\").replace(":", "\\:")
    style = (
        f"FontName={settings.render_subtitles_font},"
        f"FontSize={settings.render_subtitles_font_size},"
        f"Outline={settings.render_subtitles_outline},"
        f"MarginV={settings.render_subtitles_margin_v},"
        f"Alignment={settings.render_subtitles_alignment}"
    )
    vf = f"subtitles='{escaped_sub}':force_style='{style}'"
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_video),
        "-vf",
        vf,
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "20",
        "-c:a",
        "copy",
        "-movflags",
        "+faststart",
        str(output_video),
    ]
    subprocess.run(cmd, check=True)
    return output_video
