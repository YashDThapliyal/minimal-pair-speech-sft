"""Command-line interface for synthetic phoneme dataset generation."""

from __future__ import annotations

import argparse
from pathlib import Path

from .pipeline import generate_dataset


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m synthetic_phoneme_pipeline",
        description="Generate phoneme-aware synthetic speech datasets.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser(
        "generate",
        help="Generate wav audio and metadata.jsonl from a line-based text file.",
    )
    generate.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Text file where each non-empty line is one utterance.",
    )
    generate.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="Directory for audio/, metadata.jsonl, run_config.json, and report.md.",
    )
    generate.add_argument(
        "--model",
        required=True,
        type=Path,
        help="Piper ONNX model path.",
    )
    generate.add_argument(
        "--config",
        required=True,
        type=Path,
        help="Piper model config JSON path.",
    )
    generate.add_argument(
        "--espeak-voice",
        default="en-us",
        help="eSpeak voice used for external IPA labels. Default: en-us.",
    )
    generate.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing non-empty output directory.",
    )

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "generate":
        generate_dataset(
            input_path=args.input,
            output_dir=args.output_dir,
            model_path=args.model,
            config_path=args.config,
            overwrite=args.overwrite,
            espeak_voice=args.espeak_voice,
        )
        return

    parser.error(f"Unknown command: {args.command}")
