from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from rich.console import Console
from sqlalchemy import select

from ytshorts_ai.config import settings
from ytshorts_ai.db import get_session
from ytshorts_ai.models import Script, Section

console = Console()

FPS = 30  # CFR output for editor-friendliness (CapCut, Premiere, etc.)


def _require_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "ffmpeg not found on PATH.\n"
            "Install on macOS with: brew install ffmpeg"
        )
    if shutil.which("ffprobe") is None:
        raise RuntimeError(
            "ffprobe not found on PATH.\n"
            "Install on macOS with: brew install ffmpeg"
        )


def _ffprobe_duration_seconds(path: Path) -> float:
    """
    Returns container duration in seconds (best-effort).
    """
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=nw=1:nk=1",
        str(path),
    ]
    out = subprocess.check_output(cmd, text=True).strip()
    try:
        return float(out)
    except ValueError:
        raise RuntimeError(f"ffprobe returned non-float duration for {path}: {out!r}")


def _load_manifest(vo_root: Path, script_id: int) -> dict:
    manifest_path = vo_root / str(script_id) / "manifest.json"
    if not manifest_path.exists():
        raise RuntimeError(f"Missing VO manifest: {manifest_path}. Run vogen first.")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _build_concat_list(images_dir: Path, sections: list[tuple[int, float]]) -> str:
    """
    ffmpeg concat demuxer format:
      file 'path'
      duration 1.23
      ...
    IMPORTANT: last file must be repeated once (without duration) or ffmpeg may ignore last duration.
    """
    if not sections:
        raise ValueError("No sections passed to _build_concat_list")

    lines: list[str] = []
    for sec_num, dur in sections:
        img = images_dir / f"{sec_num}.png"
        if not img.exists():
            raise RuntimeError(f"Missing image: {img}. Run imagegen first.")

        # Absolute paths are safest with concat demuxer
        img_abs = img.resolve().as_posix()
        lines.append(f"file '{img_abs}'")

        # Avoid too tiny durations (concat can behave weirdly)
        dur = max(float(dur), 0.10)
        lines.append(f"duration {dur:.3f}")

    # Repeat last image once (concat demuxer requirement)
    last_img = (images_dir / f"{sections[-1][0]}.png").resolve().as_posix()
    lines.append(f"file '{last_img}'")

    return "\n".join(lines) + "\n"


def run(
    script_id: int,
    images_root: Path | None = None,
    vo_root: Path | None = None,
    out_path: Path | None = None,
    overwrite: bool = False,
    target_w: int = 1080,
    target_h: int = 1920,
) -> None:
    """
    Build an MP4 with per-image durations based on per-section WAV durations.

    Expects:
      outputs/images/{script_id}/1.png ...
      outputs/vo/{script_id}/manifest.json + voiceover.wav

    Produces:
      outputs/videos/{script_id}.mp4
    """
    _require_ffmpeg()

    images_dir = (Path(images_root) if images_root else Path(settings.output_images_dir)) / str(script_id)
    images_dir = images_dir.expanduser().resolve()

    vo_dir = (Path(vo_root) if vo_root else Path(settings.output_vo_dir)).expanduser().resolve()

    if not images_dir.exists():
        raise RuntimeError(f"Images folder not found: {images_dir}")

    manifest = _load_manifest(vo_dir, script_id)
    merged_wav = (vo_dir / str(script_id) / manifest["merged_wav"]).resolve()
    if not merged_wav.exists():
        raise RuntimeError(f"Missing merged VO wav: {merged_wav}. Re-run vogen.")

    # Use DB for authoritative ordering, durations from manifest
    with get_session() as session:
        script = session.get(Script, script_id)
        if not script:
            raise ValueError(f"Script id={script_id} not found in DB.")

        db_sections = list(
            session.scalars(
                select(Section)
                .where(Section.script_id == script_id)
                .order_by(Section.section_number)
            )
        )
        if not db_sections:
            raise ValueError(f"No sections found for script id={script_id}.")

    dur_map = {int(s["section_number"]): float(s["duration_sec"]) for s in manifest["sections"]}

    ordered: list[tuple[int, float]] = []
    for s in db_sections:
        n = int(s.section_number)
        if n not in dur_map:
            raise RuntimeError(f"Duration missing in manifest for section {n}. Re-run vogen.")
        ordered.append((n, dur_map[n]))

    videos_dir = Path("outputs") / "videos"
    videos_dir.mkdir(parents=True, exist_ok=True)

    final_out = (Path(out_path) if out_path else (videos_dir / f"{script_id}.mp4")).expanduser().resolve()

    if final_out.exists() and not overwrite:
        console.print(f"[yellow]Skip[/yellow] exists: {final_out}")
        return

    concat_text = _build_concat_list(images_dir=images_dir, sections=ordered)

    # Target filter: scale/pad + (optional) freeze-pad last frame so video >= audio
    # NOTE: CapCut often uses VIDEO STREAM duration, so we must guarantee it covers the full VO.
    vf_base = (
        f"scale={target_w}:{target_h}:force_original_aspect_ratio=decrease,"
        f"pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2"
    )

    audio_dur = _ffprobe_duration_seconds(merged_wav)

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)

        concat_file = td_path / "images.txt"
        concat_file.write_text(concat_text, encoding="utf-8")

        temp_video = td_path / "video_only.mp4"

        # 1) Build VIDEO-ONLY from concat list
        # Use CFR output (FPS) to avoid editor/import weirdness.
        cmd_video = [
            "ffmpeg",
            "-y" if overwrite else "-n",
            "-hide_banner",
            "-loglevel", "error",
            "-f", "concat",
            "-safe", "0",
            "-i", str(concat_file),
            "-vf", vf_base,
            "-r", str(FPS),
            "-vsync", "cfr",
            "-an",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(temp_video),
        ]

        console.rule(f"Building video-only track script_id={script_id}")
        subprocess.run(cmd_video, check=True)

        video_dur = _ffprobe_duration_seconds(temp_video)

        # 2) If video ended early, freeze-pad last frame to cover audio (plus tiny safety margin)
        #    This is the key fix for your “cut short 4–5s” CapCut issue.
        if video_dur + 0.02 < audio_dur:
            pad_sec = max(audio_dur - video_dur, 0.0) + 0.05  # small margin
            padded_video = td_path / "video_padded.mp4"

            vf_pad = vf_base + f",tpad=stop_mode=clone:stop_duration={pad_sec:.3f}"

            cmd_pad = [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel", "error",
                "-i", str(temp_video),
                "-vf", vf_pad,
                "-r", str(FPS),
                "-vsync", "cfr",
                "-an",
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                "-movflags", "+faststart",
                str(padded_video),
            ]

            console.print(
                f"[yellow]Video shorter than audio[/yellow] "
                f"({video_dur:.3f}s < {audio_dur:.3f}s). "
                f"Freeze-padding last frame by ~{pad_sec:.3f}s."
            )
            subprocess.run(cmd_pad, check=True)
            temp_video = padded_video

        # 3) Mux audio + video
        # Keep output length driven by audio; because we padded video to be >= audio,
        # `-shortest` is now safe (won’t truncate audio).
        cmd_mux = [
            "ffmpeg",
            "-y" if overwrite else "-n",
            "-hide_banner",
            "-loglevel", "error",
            "-i", str(temp_video),
            "-i", str(merged_wav),
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "192k",
            "-ar", "48000",
            "-movflags", "+faststart",
            "-shortest",
            str(final_out),
        ]

        console.rule(f"Muxing audio script_id={script_id}")
        subprocess.run(cmd_mux, check=True)

    console.print(f"[green]Saved[/green] {final_out}")
