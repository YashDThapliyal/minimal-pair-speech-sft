#!/usr/bin/env python3
"""Format generated minimal-pair audio metadata for Qwen SFT."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_openai_minimal_pair_baseline import PROMPT_NAME, SYSTEM_PROMPT, USER_PROMPT
from synthetic_phoneme_pipeline.io import write_json, write_jsonl


DEFAULT_METADATA_PATH = Path("outputs/minimal_pairs_sft_1000/metadata.jsonl")
DEFAULT_OUTPUT_DIR = Path("outputs/qwen_sft_minimal_pairs_1000")
SPLITS = ("train", "dev", "test")
REQUIRED_FIELDS = (
    "id",
    "split",
    "audio_path",
    "target_transcript",
    "target_word",
    "confusable_word",
    "pair_id",
    "context_type",
    "context_subtype",
    "prompt_name",
)
OPTIONAL_METADATA_FIELDS = (
    "sentence",
    "contrast_type",
    "contrast_position",
    "phoneme_contrast",
    "dataset_version",
    "generator_version",
    "audio_duration_sec",
    "sample_rate",
    "audio_validation_status",
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as jsonl_file:
        for line_number, line in enumerate(jsonl_file, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number} of {path}: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Line {line_number} of {path} is not a JSON object")
            records.append(record)
    return records


def repo_relative(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return str(resolved)


def resolve_audio_path(metadata_path: Path, row: dict[str, Any]) -> Path:
    audio_path = Path(row["audio_path"])
    if audio_path.is_absolute():
        return audio_path
    return metadata_path.parent / audio_path


def contains_word(text: str, word: str) -> bool:
    if not word:
        return False
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return word.lower() in tokens


def text_parts(content: Any) -> list[str]:
    if isinstance(content, str):
        return [content]
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return parts
    return []


def prompt_leaks_answer(messages: list[dict[str, Any]], target_word: str, confusable_word: str) -> bool:
    prompt_text = " ".join(
        part
        for message in messages
        if message.get("role") in {"system", "user"}
        for part in text_parts(message.get("content"))
    )
    return contains_word(prompt_text, target_word) or contains_word(prompt_text, confusable_word)


def build_messages(audio_path: str, target_transcript: str) -> list[dict[str, Any]]:
    return [
        {
            "role": "system",
            "content": [{"type": "text", "text": SYSTEM_PROMPT}],
        },
        {
            "role": "user",
            "content": [
                {"type": "audio", "audio": audio_path},
                {"type": "text", "text": USER_PROMPT},
            ],
        },
        {
            "role": "assistant",
            "content": target_transcript,
        },
    ]


def validate_required_fields(row: dict[str, Any], row_index: int) -> None:
    for field in REQUIRED_FIELDS:
        if field not in row:
            raise ValueError(f"Metadata row {row_index} missing required field: {field}")
    if row["split"] not in SPLITS:
        raise ValueError(f"Metadata row {row_index} has unsupported split: {row['split']}")


def output_audio_path(
    *,
    source_audio_path: Path,
    row: dict[str, Any],
    output_dir: Path,
    copy_audio: bool,
) -> str:
    if not copy_audio:
        return repo_relative(source_audio_path)

    audio_dir = output_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    destination = audio_dir / f"{row['id']}.wav"
    shutil.copy2(source_audio_path, destination)
    return repo_relative(destination)


def format_record(row: dict[str, Any], audio_path: str) -> dict[str, Any]:
    formatted = {field: row[field] for field in REQUIRED_FIELDS}
    formatted["audio_path"] = audio_path
    for field in OPTIONAL_METADATA_FIELDS:
        if field in row:
            formatted[field] = row[field]
    formatted["messages"] = build_messages(audio_path, row["target_transcript"])
    return formatted


def format_qwen_sft_dataset(
    *,
    metadata_path: Path,
    output_dir: Path,
    copy_audio: bool = False,
    fail_on_missing_audio: bool = True,
) -> dict[str, Any]:
    records = read_jsonl(metadata_path)
    rows_by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    split_counts: Counter[str] = Counter()
    context_counts: Counter[str] = Counter()
    context_subtype_counts: Counter[str] = Counter()
    prompt_leak_examples: list[dict[str, str]] = []
    missing_audio: list[dict[str, str]] = []

    output_dir.mkdir(parents=True, exist_ok=True)

    for index, row in enumerate(records, start=1):
        validate_required_fields(row, index)
        source_audio_path = resolve_audio_path(metadata_path, row)
        missing_reason: str | None = None
        if not source_audio_path.exists():
            missing_reason = "missing"
        elif source_audio_path.suffix.lower() != ".wav":
            missing_reason = "not_wav"
        elif source_audio_path.stat().st_size == 0:
            missing_reason = "empty"

        if missing_reason is not None:
            missing_audio.append(
                {
                    "id": str(row["id"]),
                    "audio_path": str(source_audio_path),
                    "reason": missing_reason,
                }
            )
            if fail_on_missing_audio:
                raise FileNotFoundError(
                    f"Audio for row {row['id']} is {missing_reason}: {source_audio_path}"
                )
            audio_path = repo_relative(source_audio_path)
        else:
            audio_path = output_audio_path(
                source_audio_path=source_audio_path,
                row=row,
                output_dir=output_dir,
                copy_audio=copy_audio,
            )

        formatted = format_record(row, audio_path)
        if prompt_leaks_answer(
            formatted["messages"],
            str(row["target_word"]),
            str(row["confusable_word"]),
        ):
            prompt_leak_examples.append(
                {
                    "id": str(row["id"]),
                    "target_word": str(row["target_word"]),
                    "confusable_word": str(row["confusable_word"]),
                }
            )

        rows_by_split[str(row["split"])].append(formatted)
        split_counts[str(row["split"])] += 1
        context_counts[str(row["context_type"])] += 1
        context_subtype_counts[str(row["context_subtype"])] += 1

    for split in SPLITS:
        write_jsonl(output_dir / f"{split}.jsonl", rows_by_split.get(split, []))

    output_row_counts = {split: len(rows_by_split.get(split, [])) for split in SPLITS}
    summary = {
        "metadata_path": str(metadata_path),
        "output_dir": str(output_dir),
        "total_rows": len(records),
        "split_counts": dict(sorted(split_counts.items())),
        "context_type_counts": dict(sorted(context_counts.items())),
        "context_subtype_counts": dict(sorted(context_subtype_counts.items())),
        "missing_audio_count": len(missing_audio),
        "missing_audio_examples": missing_audio[:20],
        "output_row_counts_by_split": output_row_counts,
        "copy_audio": copy_audio,
        "prompt_name": PROMPT_NAME,
        "prompt_leak_free": len(prompt_leak_examples) == 0,
        "prompt_leak_count": len(prompt_leak_examples),
        "prompt_leak_examples": prompt_leak_examples[:20],
        "prompt_leak_check_scope": "system and user prompt text only; metadata and assistant answer excluded",
    }
    write_json(output_dir / "dataset_summary.json", summary)
    return summary


def print_summary(summary: dict[str, Any]) -> None:
    print(f"Total rows: {summary['total_rows']}")
    print(f"Split counts: {summary['split_counts']}")
    print(f"Context counts: {summary['context_type_counts']}")
    print(f"Context subtype counts: {summary['context_subtype_counts']}")
    print(f"Missing audio count: {summary['missing_audio_count']}")
    print(f"Output row counts by split: {summary['output_row_counts_by_split']}")
    print(f"Prompt leak free: {summary['prompt_leak_free']}")
    print(f"Wrote Qwen SFT dataset to {summary['output_dir']}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Format generated minimal-pair metadata as Qwen SFT JSONL splits.",
    )
    parser.add_argument("--metadata-path", type=Path, default=DEFAULT_METADATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--copy-audio", action="store_true")
    parser.add_argument(
        "--fail-on-missing-audio",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fail if any referenced WAV is missing, empty, or not a .wav file.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    summary = format_qwen_sft_dataset(
        metadata_path=args.metadata_path,
        output_dir=args.output_dir,
        copy_audio=args.copy_audio,
        fail_on_missing_audio=args.fail_on_missing_audio,
    )
    print_summary(summary)


if __name__ == "__main__":
    main()
