from ytshorts_ai.services.subtitles import build_section_subtitle_entries, format_srt_timestamp


def test_format_srt_timestamp() -> None:
    assert format_srt_timestamp(0.0) == "00:00:00,000"
    assert format_srt_timestamp(61.234) == "00:01:01,234"


def test_build_section_subtitle_entries() -> None:
    entries = build_section_subtitle_entries(
        [
            {"text": "First line", "duration_sec": 1.5},
            {"text": "Second line", "duration_sec": 2.0},
        ]
    )
    assert entries[0]["start"] == 0.0
    assert entries[0]["end"] == 1.5
    assert entries[1]["start"] == 1.5
    assert entries[1]["end"] == 3.5
