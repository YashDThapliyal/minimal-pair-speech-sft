#!/usr/bin/env python3
"""Generate minimal-pair benchmark audio with the existing Piper backend."""

from __future__ import annotations

import argparse
import glob
import json
import shutil
import sys
from datetime import datetime
from importlib.util import find_spec
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from synthetic_phoneme_pipeline.io import prepare_output_dir, write_json, write_jsonl
from synthetic_phoneme_pipeline.piper_backend import (
    PHONEMIZER_COMMAND_TEMPLATE,
    config_metadata,
    extract_piper_internal_phonemes,
    find_piper_espeak_data_dir,
    load_config,
    load_piper_voice,
    phonemize,
    require_executable,
    require_file,
    synthesize_for_validation,
    synthesize_wav,
    validate_internal_ids_match,
    wav_duration_sec,
)


DEFAULT_PROMPT = (
    "Transcribe the audio exactly as spoken. Do not correct grammar, meaning, "
    "or likely word choice."
)
REQUIRED_FIELDS = {
    "id",
    "target_transcript",
    "target_word",
    "confusable_word",
    "context_type",
    "contrast_type",
}
DEFAULT_10_MANIFEST = Path("data/minimal_pairs_10.jsonl")
DEFAULT_10_OUTPUT_DIR = Path("outputs/minimal_pairs_10")
DEFAULT_100_MANIFEST = Path("data/minimal_pairs_100.jsonl")
DEFAULT_100_OUTPUT_DIR = Path("outputs/minimal_pairs_100")


def add_piper_venv_site_packages(repo_root: Path) -> None:
    """Allow this script to run from repo root even if the Piper venv is not active."""
    if find_spec("piper") is not None:
        return

    for path in sorted(
        glob.glob(str(repo_root / "experiments/piper_compatibility/.venv/lib/python*/site-packages"))
    ):
        if path not in sys.path:
            sys.path.insert(0, path)


def find_piper_executable(repo_root: Path) -> str:
    executable = shutil.which("piper")
    if executable:
        return executable

    fallback = repo_root / "experiments/piper_compatibility/.venv/bin/piper"
    if fallback.exists():
        return str(fallback)

    raise RuntimeError(
        "Missing required CLI: piper\n"
        "Activate experiments/piper_compatibility/.venv or install Piper on PATH."
    )


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing JSONL file: {path}")

    records: list[dict[str, Any]] = []
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on {path}:{line_number}: {exc}") from exc
        if not isinstance(record, dict):
            raise ValueError(f"Expected JSON object on {path}:{line_number}")
        records.append(record)

    if not records:
        raise ValueError(f"No records found in manifest: {path}")
    return records


def validate_manifest(records: list[dict[str, Any]]) -> None:
    seen_ids: set[str] = set()
    for index, record in enumerate(records, start=1):
        missing = sorted(REQUIRED_FIELDS - record.keys())
        if missing:
            raise ValueError(f"Manifest row {index} missing required field(s): {', '.join(missing)}")

        item_id = record["id"]
        if not isinstance(item_id, str) or not item_id:
            raise ValueError(f"Manifest row {index} has invalid id: {item_id!r}")
        if Path(item_id).name != item_id:
            raise ValueError(f"Manifest row {index} id must be a filename-safe basename: {item_id!r}")
        if item_id in seen_ids:
            raise ValueError(f"Duplicate manifest id: {item_id}")
        seen_ids.add(item_id)

        for field in REQUIRED_FIELDS - {"id"}:
            if not isinstance(record[field], str) or not record[field].strip():
                raise ValueError(f"Manifest row {index} field {field!r} must be a non-empty string")

        text = manifest_text(record)
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Manifest row {index} must include a non-empty 'sentence' or 'text' field")

        if "prompt" in record and record["prompt"] != DEFAULT_PROMPT:
            print(f"[warn] row {item_id} uses a custom prompt")


def manifest_text(record: dict[str, Any]) -> str:
    return str(record.get("sentence") or record.get("text") or "")


def default_output_dir_for_manifest(manifest_path: Path) -> Path:
    if manifest_path == DEFAULT_100_MANIFEST or manifest_path.name == DEFAULT_100_MANIFEST.name:
        return DEFAULT_100_OUTPUT_DIR
    return DEFAULT_10_OUTPUT_DIR


def validate_generated_wav(path: Path) -> float:
    if not path.exists():
        raise RuntimeError(f"Generated WAV is missing: {path}")
    if path.stat().st_size == 0:
        raise RuntimeError(f"Generated WAV is empty: {path}")
    duration_sec = wav_duration_sec(path)
    if duration_sec <= 0:
        raise RuntimeError(f"Generated WAV has non-positive duration: {path}")
    return duration_sec


def generate_minimal_pair_benchmark(
    *,
    manifest_path: Path,
    output_dir: Path,
    model_path: Path,
    config_path: Path,
    overwrite: bool,
    espeak_voice: str,
    limit: int | None = None,
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    run_started_at = datetime.now().astimezone()
    records = read_jsonl(manifest_path)
    validate_manifest(records)
    if limit is not None:
        if limit < 0:
            raise ValueError("--limit must be non-negative")
        records = records[:limit]

    if dry_run:
        print(
            json.dumps(
                {
                    "manifest_path": str(manifest_path),
                    "output_dir": str(output_dir),
                    "num_manifest_rows": len(records),
                    "overwrite": overwrite,
                    "status": "dry_run_no_audio_generated",
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return []

    prepare_output_dir(output_dir, overwrite=overwrite)
    require_file(model_path, "Piper model")
    require_file(config_path, "Piper config")
    add_piper_venv_site_packages(REPO_ROOT)

    piper_executable = find_piper_executable(REPO_ROOT)
    espeak_executable = require_executable("espeak-ng")
    piper_espeak_data_dir = find_piper_espeak_data_dir()

    config = load_config(config_path)
    config_info = config_metadata(config)
    voice = load_piper_voice(model_path, config_path, piper_espeak_data_dir)
    phonemizer_command = PHONEMIZER_COMMAND_TEMPLATE.format(voice=espeak_voice)

    metadata_records: list[dict[str, Any]] = []
    for record in records:
        item_id = record["id"]
        text = manifest_text(record)
        output_wav = output_dir / "audio" / f"{item_id}.wav"
        print(f"[{item_id}] generating")

        metadata = {
            **record,
            "audio_path": str(Path("audio") / f"{item_id}.wav"),
            "sample_rate": config_info.get("sample_rate"),
            "generation_backend": "piper",
            "piper_model_path": str(model_path),
            "piper_config_path": str(config_path),
            "phoneme_type": config_info.get("phoneme_type"),
            "phonemizer_command": phonemizer_command,
            "audio_validation_status": "not_started",
            "generation_error": None,
        }

        try:
            if output_wav.exists() and not overwrite:
                raise FileExistsError(
                    f"Output WAV already exists: {output_wav}. Pass --overwrite to regenerate."
                )

            external_ipa = phonemize(espeak_executable, text, espeak_voice)
            internal = extract_piper_internal_phonemes(voice, text)
            synthesis_chunks = synthesize_for_validation(voice, text)
            internal_ids_match = validate_internal_ids_match(
                item_id,
                internal["piper_internal_phoneme_ids"],
                synthesis_chunks,
            )
            synthesize_wav(
                piper_executable,
                model_path,
                config_path,
                text,
                output_wav,
                piper_espeak_data_dir,
            )
            duration_sec = validate_generated_wav(output_wav)

            metadata.update(
                {
                    "duration_sec": duration_sec,
                    "audio_duration_sec": duration_sec,
                    "phonemes_espeak_ipa": external_ipa,
                    "piper_internal_phonemes": internal["piper_internal_phonemes"],
                    "piper_internal_phoneme_ids": internal["piper_internal_phoneme_ids"],
                    "onnx_input_length": internal["onnx_input_length"],
                    "ids_from_phoneme_id_map": internal["ids_from_phoneme_id_map"],
                    "synthesis_ids_accessible": bool(synthesis_chunks),
                    "internal_ids_match_synthesis": internal_ids_match,
                    "audio_validation_status": "ok",
                }
            )
            if "num_symbols" in config_info:
                metadata["num_symbols"] = config_info["num_symbols"]
            metadata_records.append(metadata)
        except Exception as exc:
            metadata["audio_validation_status"] = "failed"
            metadata["generation_error"] = str(exc)
            metadata_records.append(metadata)
            write_jsonl(output_dir / "metadata.jsonl", metadata_records)
            raise RuntimeError(f"Generation failed for {item_id}: {exc}") from exc

    write_jsonl(output_dir / "metadata.jsonl", metadata_records)
    write_json(
        output_dir / "run_config.json",
        {
            "run_started_at": run_started_at.isoformat(timespec="seconds"),
            "manifest_path": str(manifest_path),
            "output_dir": str(output_dir),
            "model_path": str(model_path),
            "config_path": str(config_path),
            "espeak_voice": espeak_voice,
            "generation_backend": "piper",
            "num_examples": len(metadata_records),
            "limit": limit,
            **config_info,
        },
    )
    print(f"Wrote metadata to {output_dir / 'metadata.jsonl'}")
    print(f"Wrote run config to {output_dir / 'run_config.json'}")
    return metadata_records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate synthetic speech audio for a minimal-pair benchmark manifest.",
    )
    parser.add_argument(
        "--manifest-path",
        "--manifest",
        dest="manifest_path",
        type=Path,
        default=DEFAULT_10_MANIFEST,
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("experiments/piper_compatibility/models/en_US-amy-low.onnx"),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("experiments/piper_compatibility/models/en_US-amy-low.onnx.json"),
    )
    parser.add_argument("--espeak-voice", default="en-us")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output_dir = args.output_dir or default_output_dir_for_manifest(args.manifest_path)
    generate_minimal_pair_benchmark(
        manifest_path=args.manifest_path,
        output_dir=output_dir,
        model_path=args.model,
        config_path=args.config,
        overwrite=args.overwrite,
        espeak_voice=args.espeak_voice,
        limit=args.limit,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
