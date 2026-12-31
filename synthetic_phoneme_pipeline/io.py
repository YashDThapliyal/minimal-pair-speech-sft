"""Input and output helpers for dataset generation."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Iterable


def read_text_lines(input_path: Path) -> list[tuple[int, str]]:
    """Return non-empty input lines as 1-based line numbers and text."""
    if not input_path.exists():
        raise FileNotFoundError(f"Missing input text file: {input_path}")

    samples: list[tuple[int, str]] = []
    for line_number, raw_line in enumerate(
        input_path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        text = raw_line.strip()
        if text:
            samples.append((line_number, text))

    if not samples:
        raise ValueError(f"No non-empty lines found in input text file: {input_path}")

    return samples


def make_uttid(index: int) -> str:
    return f"sample_{index:06d}"


def prepare_output_dir(output_dir: Path, overwrite: bool = False) -> None:
    """Create an empty run directory, refusing to overwrite unless requested."""
    if output_dir.exists() and any(output_dir.iterdir()):
        if not overwrite:
            raise FileExistsError(
                f"Output directory already contains files: {output_dir}\n"
                "Pass --overwrite to replace this run directory."
            )
        shutil.rmtree(output_dir)

    (output_dir / "audio").mkdir(parents=True, exist_ok=True)


def write_json(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, records: Iterable[dict]) -> None:
    with path.open("w", encoding="utf-8") as jsonl_file:
        for record in records:
            jsonl_file.write(json.dumps(record, ensure_ascii=False) + "\n")
