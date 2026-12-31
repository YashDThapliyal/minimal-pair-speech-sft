#!/usr/bin/env python3
"""Run OpenAI transcription baselines for the minimal-pair benchmark."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Callable


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from synthetic_phoneme_pipeline.io import write_jsonl
from scripts.evaluate_minimal_pair_outputs import read_jsonl


PROMPT_NAME = "exact_v1"
SYSTEM_PROMPT = """You are an exact speech transcription system.

Your task is to transcribe the provided audio exactly as spoken.

The audio may contain intentionally unusual word choices, uncommon phrases, grammatical errors, or words that sound similar to other more likely words. Do not correct, normalize, paraphrase, or replace spoken words with contextually likely alternatives.

Preserve the actual spoken words as faithfully as possible. If a word sounds unusual in context, keep the word you hear rather than changing it to a more sensible word.

Return only the transcript. Do not explain your answer."""
USER_PROMPT = "Transcribe this audio exactly as spoken. Return only the transcript."
TRANSCRIPTION_PROMPT = f"{SYSTEM_PROMPT}\n\n{USER_PROMPT}"


def default_output_path(model: str) -> Path:
    if model == "gpt-4o-transcribe":
        return Path("outputs/minimal_pairs_10/openai_gpt4o_transcribe_predictions.jsonl")
    if model == "gpt-4o-mini-transcribe":
        return Path("outputs/minimal_pairs_10/openai_gpt4o_mini_transcribe_predictions.jsonl")
    safe_model = model.replace("-", "_")
    return Path(f"outputs/minimal_pairs_10/openai_{safe_model}_predictions.jsonl")


def audio_path_for_row(metadata_path: Path, row: dict[str, Any]) -> Path:
    audio_path = Path(row["audio_path"])
    if audio_path.is_absolute():
        return audio_path
    return metadata_path.parent / audio_path


def metadata_subset(records: list[dict[str, Any]], limit: int | None) -> list[dict[str, Any]]:
    if limit is None:
        return records
    if limit < 0:
        raise ValueError("--limit must be non-negative")
    return records[:limit]


def extract_transcription_text(response: Any) -> str:
    if isinstance(response, str):
        return response.strip()
    text = getattr(response, "text", None)
    if isinstance(text, str):
        return text.strip()
    if isinstance(response, dict) and isinstance(response.get("text"), str):
        return response["text"].strip()
    return str(response).strip()


def transcribe_with_openai(audio_path: Path, model: str, transcription_prompt: str) -> str:
    from openai import OpenAI

    client = OpenAI()
    with audio_path.open("rb") as audio_file:
        response = client.audio.transcriptions.create(
            file=audio_file,
            model=model,
            prompt=transcription_prompt,
        )
    return extract_transcription_text(response)


def build_prediction_row(
    *,
    row: dict[str, Any],
    metadata_path: Path,
    model: str,
    prediction: str,
    error: str | None = None,
) -> dict[str, Any]:
    output = {
        "id": row["id"],
        "audio_path": row["audio_path"],
        "target_transcript": row["target_transcript"],
        "target_word": row["target_word"],
        "confusable_word": row["confusable_word"],
        "context_type": row["context_type"],
        "model": model,
        "prompt_name": PROMPT_NAME,
        "transcription_prompt": TRANSCRIPTION_PROMPT,
        "prediction": prediction,
        "model_output": prediction,
    }
    if error is not None:
        output["error"] = error
    return output


def run_openai_baseline(
    *,
    metadata_path: Path,
    output_path: Path,
    model: str,
    limit: int | None = None,
    dry_run: bool = False,
    transcribe_fn: Callable[[Path, str, str], str] = transcribe_with_openai,
) -> list[dict[str, Any]]:
    records = metadata_subset(read_jsonl(metadata_path), limit)
    predictions: list[dict[str, Any]] = []

    if (
        not dry_run
        and transcribe_fn is transcribe_with_openai
        and not os.environ.get("OPENAI_API_KEY")
    ):
        raise RuntimeError("OPENAI_API_KEY is not set")

    for row in records:
        audio_path = audio_path_for_row(metadata_path, row)
        print(f"[{row['id']}] OpenAI {model}")

        if dry_run:
            predictions.append(
                build_prediction_row(
                    row=row,
                    metadata_path=metadata_path,
                    model=model,
                    prediction="",
                    error="dry_run",
                )
            )
            continue

        try:
            if not audio_path.exists() or audio_path.stat().st_size == 0:
                raise FileNotFoundError(f"Missing or empty audio file: {audio_path}")
            prediction = transcribe_fn(audio_path, model, TRANSCRIPTION_PROMPT)
            predictions.append(
                build_prediction_row(
                    row=row,
                    metadata_path=metadata_path,
                    model=model,
                    prediction=prediction,
                )
            )
        except Exception as exc:  # noqa: BLE001 - keep benchmark runs inspectable.
            predictions.append(
                build_prediction_row(
                    row=row,
                    metadata_path=metadata_path,
                    model=model,
                    prediction="",
                    error=str(exc),
                )
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_path, predictions)
    print(f"Wrote {len(predictions)} prediction row(s) to {output_path}")
    return predictions


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run OpenAI transcription baselines on minimal-pair WAV files.",
    )
    parser.add_argument(
        "--metadata-path",
        type=Path,
        default=Path("outputs/minimal_pairs_10/metadata.jsonl"),
    )
    parser.add_argument("--output-path", type=Path)
    parser.add_argument("--model", default="gpt-4o-transcribe")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output_path = args.output_path or default_output_path(args.model)
    run_openai_baseline(
        metadata_path=args.metadata_path,
        output_path=output_path,
        model=args.model,
        limit=args.limit,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
