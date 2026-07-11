from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
import uvicorn

from ytshorts_ai.db import engine
from ytshorts_ai.models import Base
from ytshorts_ai.modules import imagegen, scriptgen, vogen, videogen
from ytshorts_ai.modules import lf_sceneplan, lf_imagegen, lf_videogen
from ytshorts_ai.config import settings

app = typer.Typer(add_completion=False)
console = Console()


@app.command("init-db")
def init_db() -> None:
    """Create DB tables."""
    Path("data").mkdir(parents=True, exist_ok=True)
    Base.metadata.create_all(bind=engine)
    console.print("[green]DB initialized[/green]")


@app.command("scriptgen")
def cmd_scriptgen(
    csv: Path = typer.Option(..., "--csv", exists=True, readable=True, help="CSV file containing Title and Content Guidelines columns"),
    temperature: float = typer.Option(0.4, "--temperature", help="LLM temperature"),
) -> None:
    """Generate scripts/prompts/metadata from CSV and store in DB."""
    scriptgen.run(csv_path=csv, temperature=temperature)


@app.command("imagegen")
def cmd_imagegen(
    script_id: int = typer.Option(..., "--script-id", min=1),
    out_dir: Path | None = typer.Option(None, "--out-dir", help="Override output images root dir"),
    overwrite: bool = typer.Option(False, "--overwrite"),
) -> None:
    """Generate all section images for the given script_id."""
    imagegen.run(script_id=script_id, output_dir=out_dir, overwrite=overwrite)


@app.command("vogen")
def cmd_vogen(
    script_id: int = typer.Option(..., "--script-id", min=1),
    out_dir: Path | None = typer.Option(None, "--out-dir", help="Override output VO root dir"),
    voice: str | None = typer.Option(None, "--voice", help="Gemini prebuilt voice name"),
    style: str | None = typer.Option(None, "--style", help="Style/pacing instructions (prepended to text)"),
    overwrite: bool = typer.Option(False, "--overwrite"),
) -> None:
    """Generate a single voiceover WAV for the given script_id."""
    vogen.run(script_id=script_id, output_dir=out_dir, voice_name=voice, style=style, overwrite=overwrite)


@app.command("videogen")
def cmd_videogen(
    script_id: int = typer.Option(..., "--script-id", min=1),
    images_dir: Path | None = typer.Option(None, "--images-dir", help="Override images root dir"),
    vo_dir: Path | None = typer.Option(None, "--vo-dir", help="Override VO root dir"),
    out: Path | None = typer.Option(None, "--out", help="Output mp4 path"),
    overwrite: bool = typer.Option(False, "--overwrite"),
) -> None:
    """Build MP4 from section images + per-section VO durations."""
    videogen.run(
        script_id=script_id,
        images_root=images_dir,
        vo_root=vo_dir,
        out_path=out,
        overwrite=overwrite,
    )


# -----------------------------
# LONG-FORM COMMANDS
# -----------------------------

@app.command("lf-sceneplan")
def cmd_lf_sceneplan(
    script_id: int = typer.Option(..., "--script-id", min=1),
    target_scene_sec: float = typer.Option(45.0, "--target-scene-sec", help="Target seconds per image/scene"),
    min_scene_sec: float = typer.Option(25.0, "--min-scene-sec"),
    max_scene_sec: float = typer.Option(70.0, "--max-scene-sec"),
) -> None:
    """Group VO sections into long-form scenes (e.g. ~45s per image)."""
    lf_sceneplan.build_scenes(
        script_id=script_id,
        target_scene_sec=target_scene_sec,
        min_scene_sec=min_scene_sec,
        max_scene_sec=max_scene_sec,
    )


@app.command("lf-imagegen")
def cmd_lf_imagegen(
    script_id: int = typer.Option(..., "--script-id", min=1),
    overwrite: bool = typer.Option(False, "--overwrite"),
) -> None:
    """
    Generate long-form images with THEIR OWN anchor:
      outputs/longform/{script_id}/anchor.png
      outputs/longform/{script_id}/images/01.png...
    """
    lf_imagegen.run(script_id=script_id, overwrite=overwrite)


@app.command("lf-videogen")
def cmd_lf_videogen(
    script_id: int = typer.Option(..., "--script-id", min=1),
    overwrite: bool = typer.Option(False, "--overwrite"),
) -> None:
    """Build long-form MP4 using long-form scene images + merged voiceover."""
    lf_videogen.run(script_id=script_id, overwrite=overwrite)


@app.command("serve-api")
def cmd_serve_api(
    host: str = typer.Option(settings.api_host, "--host"),
    port: int = typer.Option(settings.api_port, "--port"),
) -> None:
    """Run the short-form factory HTTP API."""
    uvicorn.run("ytshorts_ai.api.app:app", host=host, port=port, reload=False)


def main() -> None:
    app()
