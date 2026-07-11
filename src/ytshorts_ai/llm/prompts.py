from __future__ import annotations

SCRIPTGEN_SYSTEM_PROMPT = (
    "You are an expert YouTube Shorts scriptwriter and cinematic still-image prompt designer. "
    "You MUST output ONLY valid JSON that matches the requested schema."
)


def scriptgen_user_prompt(title: str, guidelines: str) -> str:
    return f"""
Create a YouTube Shorts pack.

Input:
- Title: {title}
- Content Guidelines: {guidelines}

Requirements:
- Create a script split into numbered sections (1..N).
- For each section output:
  - section_number (int)
  - vo_line (string, short narration line)
  - image_prompt (string, cinematic still-image prompt)
- Also output YouTube Shorts metadata:
  - description
  - hashtags (list of strings)
  - tags (list of strings)
- Language: English

Output strictly as JSON with this schema:

{{
  "sections": [
    {{
      "section_number": 1,
      "vo_line": "...",
      "image_prompt": "..."
    }}
  ],
  "yt": {{
    "description": "...",
    "hashtags": ["#tag1", "#tag2"],
    "tags": ["tag1", "tag2"]
  }}
}}

Important:
- Return ONLY valid JSON. No markdown. No extra commentary.
""".strip()
