#!/usr/bin/env python3
"""Print a compact markdown table for minimal-pair evaluation summaries."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


DEFAULT_NOTES = {
    "gpt-4o-transcribe": "No autocorrections",
    "gpt-4o-mini-transcribe": "Autocorrected tree -> three",
}


def read_summary(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing summary JSON: {path}")
    try:
        summary = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in summary file: {path}") from exc
    if not isinstance(summary, dict):
        raise ValueError(f"Expected summary object in: {path}")
    return summary


def model_name(summary: dict[str, Any], path: Path) -> str:
    model = summary.get("model")
    if isinstance(model, str) and model:
        return model

    models = summary.get("models")
    if isinstance(models, list) and len(models) == 1 and isinstance(models[0], str):
        return models[0]

    stem = path.stem
    for suffix in ("_summary", "_minimal_pair_summary"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
    return stem


def note_for_summary(summary: dict[str, Any], model: str) -> str:
    examples = summary.get("autocorrected_examples")
    if isinstance(examples, list) and examples:
        first = examples[0]
        target = first.get("target_word")
        confusable = first.get("confusable_word")
        if isinstance(target, str) and isinstance(confusable, str):
            return f"Autocorrected {target} -> {confusable}"
        return "Autocorrections present"

    if summary.get("autocorrected_count", 0) == 0:
        return DEFAULT_NOTES.get(model, "No autocorrections")

    return DEFAULT_NOTES.get(model, "Autocorrections present")


def format_percent(value: Any) -> str:
    if not isinstance(value, (int, float)):
        value = 0.0
    return f"{value * 100:.1f}%"


def summary_table_rows(summary_paths: list[Path]) -> list[list[str]]:
    rows: list[list[str]] = []
    for path in summary_paths:
        summary = read_summary(path)
        model = model_name(summary, path)
        rows.append(
            [
                model,
                str(summary.get("total_examples", 0)),
                format_percent(summary.get("minimal_pair_preservation_accuracy", 0.0)),
                format_percent(summary.get("autocorrection_rate", 0.0)),
                str(summary.get("ambiguous_or_extra_count", 0)),
                f"{summary.get('average_wer', 0.0):.4f}",
                note_for_summary(summary, model),
            ]
        )
    return rows


def markdown_table(rows: list[list[str]]) -> str:
    lines = [
        "| Model | Total | Preservation Accuracy | Autocorrection Rate | Ambiguous/Extra | Average WER | Notes |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Summarize one or more minimal-pair evaluation summary JSON files.",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        action="append",
        required=True,
        help="Summary JSON path. Pass multiple times to compare models.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    sys.stdout.write(markdown_table(summary_table_rows(args.summary)) + "\n")


if __name__ == "__main__":
    main()
