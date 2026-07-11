from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from rich.console import Console

from ytshorts_ai.config import settings

console = Console()


def _require_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found on PATH.\nInstall on macOS with: brew install ffmpeg")


def _load_vo_manifest(vo_dir: Path, script_id: int) -> dict:
    p = vo_dir / str(script_id) / "manifest.json"
    if not p.exists():
        raise RuntimeError(f"Missing VO manifest: {p}. Run vogen first.")
    return json.loads(p.read_text(encoding="utf-8"))


def _load_scenes(long_dir: Path, script_id: int) -> dict:
    p = long_dir / str(script_id) / "scenes.json"
    if not p.exists():
        raise RuntimeError(f"Missing scenes.json: {p}. Run lf-sceneplan first.")
    return json.loads(p.read_text(encoding="utf-8"))


def _build_concat_list(images_dir: Path, scenes: list[dict]) -> str:
    lines: list[str] = []
    for sc in scenes:
        n = int(sc["scene_number"])
        dur = float(sc["duration_sec"])
        img = images_dir / f"{n:02d}.png"
        if not img.exists():
            raise RuntimeError(f"Missing scene image: {img}. Run lf-imagegen first.")
        lines.append(f"file '{img.as_posix()}'")
        lines.append(f"duration {max(dur, 0.10):.3f}")

    last_img = images_dir / f"{int(scenes[-1]['scene_number']):02d}.png"
    lines.append(f"file '{last_img.as_posix()}'")
    return "\n".join(lines) + "\n"


def run(
    script_id: int,
    overwrite: bool = False,
    target_w: int = 1080,
    target_h: int = 1920,
) -> None:
    """
    Build long-form MP4 from:
      outputs/longform/{script_id}/images/XX.png
      outputs/longform/{script_id}/scenes.json
      outputs/vo/{script_id}/voiceover.wav

    Produces:
      outputs/videos_long/{script_id}.mp4
    """
    _require_ffmpeg()

    long_dir = Path("outputs") / "longform"
    images_dir = (long_dir / str(script_id) / "images").resolve()
    if not images_dir.exists():
        raise RuntimeError(f"Missing long images dir: {images_dir}")

    vo_dir = Path(settings.output_vo_dir).expanduser().resolve()
    vo_manifest = _load_vo_manifest(vo_dir, script_id)
    merged_wav = (vo_dir / str(script_id) / vo_manifest["merged_wav"]).resolve()
    if not merged_wav.exists():
        raise RuntimeError(f"Missing merged voiceover wav: {merged_wav}. Run vogen first.")

    scenes_doc = _load_scenes(long_dir, script_id)
    scenes = scenes_doc.get("scenes", [])
    if not scenes:
        raise RuntimeError("scenes.json has no scenes.")

    out_dir = Path("outputs") / "videos_long"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = (out_dir / f"{script_id}.mp4").resolve()

    if out_path.exists() and not overwrite:
        console.print(f"[yellow]Skip[/yellow] exists: {out_path}")
        return

    concat_text = _build_concat_list(images_dir=images_dir, scenes=scenes)

    with tempfile.TemporaryDirectory() as td:
        concat_file = Path(td) / "images.txt"
        concat_file.write_text(concat_text, encoding="utf-8")

        vf = f"scale={target_w}:{target_h}:force_original_aspect_ratio=decrease,pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2"

        cmd = [
            "ffmpeg",
            "-y" if overwrite else "-n",
            "-f", "concat",
            "-safe", "0",
            "-i", str(concat_file),
            "-i", str(merged_wav),
            "-vf", vf,
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-shortest",
            str(out_path),
        ]

        console.rule(f"Building LONG video script_id={script_id}")
        subprocess.run(cmd, check=True)

    console.print(f"[green]Saved[/green] {out_path}")
