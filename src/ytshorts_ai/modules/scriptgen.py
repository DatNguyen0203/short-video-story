from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import List, Dict, Any

from pydantic import BaseModel, Field, ValidationError, ConfigDict, AliasChoices
from rich.console import Console
from sqlalchemy.orm import Session

from ytshorts_ai.config import settings
from ytshorts_ai.db import get_session
from ytshorts_ai.llm.openai_client import chat_json
from ytshorts_ai.llm.prompts import SCRIPTGEN_SYSTEM_PROMPT, scriptgen_user_prompt
from ytshorts_ai.models import Script, Section

console = Console()


# ----------------------------
# Pydantic output schemas
# ----------------------------

class YTMetadata(BaseModel):
    description: str
    hashtags: list[str]
    tags: list[str]


class SectionOut(BaseModel):
    section_number: int
    vo_line: str
    image_prompt: str


class ScriptGenOut(BaseModel):
    """
    Accepts:
      - language or lang (defaults to 'en' if missing)
      - youtube or yt (alias)
    """
    model_config = ConfigDict(populate_by_name=True)

    language: str = Field(default="en", validation_alias=AliasChoices("language", "lang"))
    sections: list[SectionOut]
    youtube: YTMetadata = Field(validation_alias=AliasChoices("youtube", "yt"))


# ----------------------------
# Helpers
# ----------------------------

def _read_csv_rows(path: Path) -> List[dict]:
    rows: List[dict] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            title = (r.get("Title") or "").strip()
            if not title:
                continue
            rows.append({
                "Title": title,
                "Content Guidelines": (r.get("Content Guidelines") or "").strip(),
            })
    if not rows:
        raise ValueError("CSV contained no usable rows. Ensure headers: Title, Content Guidelines")
    return rows


def _norm_hashtag(h: str) -> str:
    h = (h or "").strip()
    if not h:
        return ""
    return h if h.startswith("#") else f"#{h}"


def _coerce_raw_to_dict(raw: Any) -> Dict[str, Any]:
    """
    chat_json() should return a dict, but in case it returns a JSON string,
    coerce it here.
    """
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        raw_str = raw.strip()
        try:
            val = json.loads(raw_str)
            if isinstance(val, dict):
                return val
        except json.JSONDecodeError:
            pass
    raise TypeError(f"Expected dict-like JSON output, got {type(raw)}")


def _validate_postprocess(out: ScriptGenOut) -> ScriptGenOut:
    # Ensure non-empty sections
    if not out.sections:
        raise ValueError("Model returned zero sections.")

    # Sort sections for consistent output
    out.sections.sort(key=lambda s: s.section_number)

    # Ensure no duplicate section numbers (would violate DB unique constraint)
    seen = set()
    for s in out.sections:
        if s.section_number in seen:
            raise ValueError(f"Duplicate section_number from model: {s.section_number}")
        seen.add(s.section_number)

    return out


def _store_script(session: Session, title: str, guidelines: str, out: ScriptGenOut, raw: dict) -> Script:
    hashtags = " ".join([_norm_hashtag(h) for h in out.youtube.hashtags if (h or "").strip()])
    tags = ", ".join([t.strip() for t in out.youtube.tags if (t or "").strip()])

    script = Script(
        title=title,
        content_guidelines=guidelines,
        description=out.youtube.description.strip(),
        hashtags=hashtags.strip(),
        tags=tags.strip(),
        raw_model_output=json.dumps(raw, ensure_ascii=False),
    )
    session.add(script)
    session.flush()  # get script.id

    for s in out.sections:
        session.add(Section(
            script_id=script.id,
            section_number=s.section_number,
            vo_line=s.vo_line.strip(),
            image_prompt=s.image_prompt.strip(),
        ))

    session.commit()
    session.refresh(script)
    return script


# ----------------------------
# Public entrypoint
# ----------------------------

def run(csv_path: Path, temperature: float = 0.4) -> None:
    csv_path = csv_path.expanduser().resolve()
    rows = _read_csv_rows(csv_path)

    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is missing. Put it in your .env")

    Path("data").mkdir(parents=True, exist_ok=True)

    with get_session() as session:
        for idx, row in enumerate(rows, start=1):
            title = row["Title"]
            guidelines = row["Content Guidelines"]
            console.rule(f"[{idx}/{len(rows)}] Generating: {title}")

            raw_any = chat_json(
                model=settings.openai_text_model,
                system=SCRIPTGEN_SYSTEM_PROMPT,
                user=scriptgen_user_prompt(title, guidelines),
                temperature=temperature,
            )

            raw = _coerce_raw_to_dict(raw_any)

            try:
                out = ScriptGenOut.model_validate(raw)
                out = _validate_postprocess(out)
            except (ValidationError, ValueError, TypeError) as e:
                console.print("[red]Model output failed validation.[/red]")
                console.print(e)
                console.print("Raw output:")
                console.print_json(data=raw)
                raise

            script = _store_script(session, title, guidelines, out, raw)
            console.print(f"[green]Saved script_id={script.id}[/green]")
