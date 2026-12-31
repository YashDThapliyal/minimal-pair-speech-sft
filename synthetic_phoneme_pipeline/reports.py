"""Report generation for dataset runs."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path


def write_report(
    path: Path,
    *,
    run_started_at: datetime,
    input_path: Path,
    output_dir: Path,
    model_path: Path,
    config_path: Path,
    records: list[dict],
    failures: list[dict],
    phonemizer_command: str,
) -> None:
    lines = [
        "# Synthetic Phoneme Dataset Run",
        "",
        "## Summary",
        "",
        f"- Date/time of run: {run_started_at.isoformat(timespec='seconds')}",
        f"- Input text file: `{input_path}`",
        f"- Output directory: `{output_dir}`",
        f"- Model: `{model_path}`",
        f"- Config: `{config_path}`",
        f"- Phonemizer command: `{phonemizer_command}`",
        f"- Successful samples: {len(records)}",
        f"- Failed samples: {len(failures)}",
        f"- Metadata manifest: `metadata.jsonl`",
        f"- Audio directory: `audio/`",
        "",
        "## Metadata",
        "",
        "Each line in `metadata.jsonl` is one supervised-label record. The `audio_path` field points to the wav file for that row.",
        "",
    ]

    if records:
        lines.extend(
            [
                "## Generated Samples",
                "",
                "| uttid | input_line_number | text | audio_path | duration_sec |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for record in records:
            lines.append(
                "| "
                + " | ".join(
                    [
                        _cell(record["uttid"]),
                        _cell(record["input_line_number"]),
                        _cell(record["text"]),
                        _cell(record["audio_path"]),
                        _cell(record["duration_sec"]),
                    ]
                )
                + " |"
            )
        lines.append("")

    if failures:
        lines.extend(
            [
                "## Failures",
                "",
                "| input_line_number | text | error |",
                "| --- | --- | --- |",
            ]
        )
        for failure in failures:
            lines.append(
                "| "
                + " | ".join(
                    [
                        _cell(failure["input_line_number"]),
                        _cell(failure["text"]),
                        _cell(failure["error"]),
                    ]
                )
                + " |"
            )
        lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


def _cell(value: object) -> str:
    text = str(value).replace("\n", " ")
    return text.replace("|", "\\|")
