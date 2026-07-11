from __future__ import annotations

import base64
import json
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Tuple

import httpx
from rich.console import Console

from ytshorts_ai.config import settings
from ytshorts_ai.db import get_session
from ytshorts_ai.llm.openai_client import chat_json
from ytshorts_ai.models import Section

console = Console()


# -----------------------------
# WAV utils
# -----------------------------
def _write_wav(
    out_path: Path,
    pcm_bytes: bytes,
    channels: int = 1,
    rate: int = 24000,
    sample_width: int = 2,
) -> None:
    """
    Write raw PCM frames into a WAV container.
    NOTE: If Gemini already returns a WAV container, do NOT call this.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(rate)
        wf.writeframes(pcm_bytes)


def _wav_duration_sec(path: Path) -> float:
    with wave.open(str(path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        if rate <= 0:
            return 0.0
        return float(frames) / float(rate)


def _read_wav_params(path: Path) -> tuple[int, int, int]:
    """(nchannels, framerate, sampwidth)"""
    with wave.open(str(path), "rb") as wf:
        return wf.getnchannels(), wf.getframerate(), wf.getsampwidth()


def _read_wav_frames(path: Path) -> bytes:
    with wave.open(str(path), "rb") as wf:
        return wf.readframes(wf.getnframes())


def _concat_wavs(out_path: Path, wav_paths: Iterable[Path]) -> None:
    wav_paths = list(wav_paths)
    if not wav_paths:
        raise ValueError("No WAVs to concatenate")

    # Verify all WAVs share the same format
    ch0, rate0, sw0 = _read_wav_params(wav_paths[0])
    frames_all: list[bytes] = []

    for p in wav_paths:
        ch, rate, sw = _read_wav_params(p)
        if (ch, rate, sw) != (ch0, rate0, sw0):
            raise RuntimeError(
                f"WAV format mismatch.\n"
                f"First: channels={ch0}, rate={rate0}, sampwidth={sw0}\n"
                f"{p.name}: channels={ch}, rate={rate}, sampwidth={sw}"
            )
        frames_all.append(_read_wav_frames(p))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(ch0)
        wf.setsampwidth(sw0)
        wf.setframerate(rate0)
        for chunk in frames_all:
            wf.writeframes(chunk)


# -----------------------------
# Gemini TTS robust parsing
# -----------------------------
class GeminiTTSError(RuntimeError):
    pass


@dataclass
class GeminiAudio:
    audio_bytes: bytes
    mime_type: str


def _extract_gemini_audio(data: dict) -> GeminiAudio:
    """
    Expected success shape (typical):
      {
        "candidates":[
          {
            "content":{
              "parts":[
                {"inlineData":{"mimeType":"audio/xxx","data":"BASE64..."}}
              ]
            },
            "finishReason":"STOP"
          }
        ]
      }

    Failure shape can be (what you saw):
      {"candidates":[{"finishReason":"OTHER","index":0}], ...}
    """
    cands = data.get("candidates") or []
    if not cands:
        raise GeminiTTSError(f"No candidates in response: {data}")

    cand0 = cands[0] or {}
    finish = cand0.get("finishReason", "UNKNOWN")

    content = cand0.get("content")
    if not content:
        raise GeminiTTSError(
            f"Gemini returned no content (finishReason={finish}). Full response: {data}"
        )

    parts = content.get("parts") or []
    for p in parts:
        inline = p.get("inlineData") or {}
        b64 = inline.get("data")
        mime = inline.get("mimeType") or "application/octet-stream"
        if b64:
            try:
                raw = base64.b64decode(b64)
            except Exception as e:
                raise GeminiTTSError(f"Failed to base64 decode inlineData.data. mime={mime}") from e
            return GeminiAudio(audio_bytes=raw, mime_type=mime)

    raise GeminiTTSError(
        f"Gemini content.parts had no inlineData.data (finishReason={finish}). Full response: {data}"
    )


def _looks_like_wav_container(b: bytes) -> bool:
    # WAV header: "RIFF....WAVE"
    return len(b) >= 12 and b[0:4] == b"RIFF" and b[8:12] == b"WAVE"


def _gemini_tts(*, text: str, voice_name: str, model: str) -> GeminiAudio:
    """Call Gemini Native TTS (Gemini API) and return audio bytes + mime_type."""
    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY is missing. Put it in your .env")

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "contents": [{"parts": [{"text": text}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {
                "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice_name}}
            },
        },
    }

    headers = {
        "x-goog-api-key": settings.gemini_api_key,
        "Content-Type": "application/json",
    }

    with httpx.Client(timeout=120.0) as client:
        resp = client.post(url, json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()

    return _extract_gemini_audio(data)


# -----------------------------
# Text rewrite fallback (OpenAI)
# -----------------------------
def _rewrite_tts_text(*, original_text: str, reason: str) -> str:
    """
    Rewrite TTS text to be simpler and less error-prone for TTS models.
    Helps when Gemini returns finishReason=OTHER or blocks silently.
    """
    system = (
        "Rewrite text for text-to-speech robustness.\n"
        "Rules:\n"
        "- Keep the meaning.\n"
        "- Use simple punctuation.\n"
        "- Expand ranges like “7–9” into words (e.g., 'seven to nine').\n"
        "- Avoid violent/graphic wording.\n"
        "- Avoid medical advice phrasing; use general wellness phrasing.\n"
        "- Remove weird symbols/emojis.\n"
        "- Output JSON exactly: {\"tts_text\": \"...\"}\n"
    )

    user = (
        f"Failure reason: {reason}\n\n"
        f"Original text:\n{original_text}\n"
    )

    out = chat_json(
        model=settings.openai_text_model,  # your gpt-5.2
        system=system,
        user=user,
        temperature=0.2,
    )

    t = (out or {}).get("tts_text")
    if isinstance(t, str) and t.strip():
        return t.strip()

    # fallback: minimal cleanup
    return (
        original_text.replace("–", "-")
        .replace("—", "-")
        .replace("…", ".")
    )


def _tts_with_retries(
    *,
    text: str,
    voice_name: str,
    model: str,
    max_retries: int,
    max_rewrites: int,
) -> GeminiAudio:
    """
    Try Gemini TTS with:
      - transient retries
      - then rewrite text using OpenAI and try again
    """
    current = text
    rewrites_used = 0

    while True:
        attempt = 0
        last_err: Optional[Exception] = None

        while attempt <= max_retries:
            try:
                if attempt > 0:
                    # small backoff
                    time.sleep(0.8 * attempt)
                return _gemini_tts(text=current, voice_name=voice_name, model=model)
            except Exception as e:
                last_err = e
                attempt += 1
                if attempt <= max_retries:
                    console.print(
                        f"[yellow]Gemini TTS failed (attempt {attempt}/{max_retries}). "
                        f"{type(e).__name__}: {e}[/yellow]"
                    )

        # If we exhausted retries, try rewrite
        if rewrites_used < max_rewrites:
            rewrites_used += 1
            reason = f"{type(last_err).__name__}: {last_err}" if last_err else "unknown"
            console.print(f"[yellow]Rewriting TTS text (rewrite {rewrites_used}/{max_rewrites})...[/yellow]")
            current = _rewrite_tts_text(original_text=current, reason=reason)
            continue

        # Give up
        reason = f"{type(last_err).__name__}: {last_err}" if last_err else "unknown"
        raise RuntimeError(f"Gemini TTS failed after retries+rewrites. Last error: {reason}") from last_err


# -----------------------------
# Main
# -----------------------------
def run(
    script_id: int,
    output_dir: Path | None = None,
    voice_name: str | None = None,
    style: str | None = None,
    overwrite: bool = False,
    max_tts_retries: int = 2,
    max_tts_rewrites: int = 2,
) -> None:
    """
    Generate VO per section, then concatenate into voiceover.wav + manifest.json.

    Outputs:
      outputs/vo/{script_id}/sections/01.wav ...
      outputs/vo/{script_id}/voiceover.wav
      outputs/vo/{script_id}/manifest.json
    """
    out_root = Path(output_dir or settings.output_vo_dir).expanduser().resolve()
    script_folder = out_root / str(script_id)
    sections_folder = script_folder / "sections"
    sections_folder.mkdir(parents=True, exist_ok=True)

    manifest_path = script_folder / "manifest.json"
    merged_path = script_folder / "voiceover.wav"

    with get_session() as session:
        sections = (
            session.query(Section)
            .filter(Section.script_id == script_id)
            .order_by(Section.section_number.asc())
            .all()
        )
        if not sections:
            raise ValueError(f"No sections found for script_id={script_id}")

    vn = voice_name or settings.gemini_tts_voice

    # 1) Generate per-section WAVs (skip if exists unless overwrite)
    console.rule(f"Generating VO sections for script_id={script_id}")

    generated_any = False
    wav_paths: list[Path] = []

    for s in sections:
        sec_num = int(s.section_number)
        out_wav = sections_folder / f"{sec_num:02d}.wav"
        wav_paths.append(out_wav)

        if out_wav.exists() and not overwrite:
            console.print(f"[yellow]Skip[/yellow] exists: {out_wav.name}")
            continue

        text = (s.vo_line or "").strip()
        if not text:
            raise ValueError(f"Empty vo_line for script_id={script_id} section={sec_num}")

        tts_text = f"{style.strip()}\n\n{text}" if style and style.strip() else text

        console.print(f"[cyan]TTS section {sec_num:02d}[/cyan]")

        audio = _tts_with_retries(
            text=tts_text,
            voice_name=vn,
            model=settings.gemini_tts_model,
            max_retries=max_tts_retries,
            max_rewrites=max_tts_rewrites,
        )

        # If Gemini returned a full WAV container, write bytes directly.
        # Otherwise assume raw PCM and wrap into WAV using our configured rate.
        if audio.mime_type.lower() == "audio/wav" or _looks_like_wav_container(audio.audio_bytes):
            out_wav.parent.mkdir(parents=True, exist_ok=True)
            out_wav.write_bytes(audio.audio_bytes)
        else:
            _write_wav(
                out_wav,
                pcm_bytes=audio.audio_bytes,
                rate=settings.gemini_tts_sample_rate,
            )

        generated_any = True
        console.print(f"[green]Saved[/green] {out_wav}")

    # 2) Build/refresh manifest (always; cheap and useful)
    sections_meta = []
    total = 0.0
    for s in sections:
        sec_num = int(s.section_number)
        p = sections_folder / f"{sec_num:02d}.wav"
        if not p.exists():
            raise RuntimeError(f"Missing section wav: {p} (re-run vogen)")
        dur = _wav_duration_sec(p)
        total += dur
        sections_meta.append(
            {
                "section_number": sec_num,
                "wav": str(p.relative_to(script_folder).as_posix()),
                "duration_sec": round(dur, 3),
            }
        )

    manifest = {
        "script_id": script_id,
        "voice": vn,
        "tts_model": settings.gemini_tts_model,
        "sample_rate": settings.gemini_tts_sample_rate,
        "sections": sections_meta,
        "merged_wav": "voiceover.wav",
        "total_duration_sec": round(total, 3),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    console.print(f"[green]Wrote[/green] {manifest_path}")

    # 3) Concatenate into merged voiceover.wav
    # If merged exists and not overwrite, we still regenerate it if any new section was generated (or it’s missing).
    should_build_merged = overwrite or generated_any or (not merged_path.exists())
    if should_build_merged:
        console.print("[cyan]Building merged voiceover.wav...[/cyan]")
        _concat_wavs(merged_path, wav_paths)
        console.print(f"[green]Saved[/green] {merged_path}")
    else:
        console.print(f"[yellow]Skip[/yellow] exists: {merged_path}")
