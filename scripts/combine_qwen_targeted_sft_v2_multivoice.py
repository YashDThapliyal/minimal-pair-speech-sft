#!/usr/bin/env python3
"""Combine validated Amy, Lessac, and Ryan targeted SFT metadata for Qwen."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.format_qwen_sft_dataset import (
    format_qwen_sft_dataset,
    read_jsonl,
    resolve_audio_path,
)
from synthetic_phoneme_pipeline.io import write_json, write_jsonl


DEFAULT_AMY = Path("outputs/qwen_targeted_sft_v2/metadata.jsonl")
DEFAULT_LESSAC = Path("outputs/qwen_targeted_sft_v2_multivoice/lessac_medium/metadata.jsonl")
DEFAULT_RYAN = Path("outputs/qwen_targeted_sft_v2_multivoice/ryan_high/metadata.jsonl")
DEFAULT_OUTPUT_DIR = Path("outputs/qwen_targeted_sft_v2_multivoice/combined")


def combine(metadata_paths: list[Path]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for metadata_path in metadata_paths:
        for row in read_jsonl(metadata_path):
            item_id = str(row["id"])
            if item_id in seen_ids:
                raise ValueError(f"Duplicate id across voice metadata: {item_id}")
            if row.get("audio_validation_status") != "ok":
                raise ValueError(f"Audio validation did not pass for {item_id}")
            if row.get("internal_ids_match_synthesis") is not True:
                raise ValueError(f"Piper synthesis IDs do not match for {item_id}")
            audio_path = resolve_audio_path(metadata_path, row)
            if not audio_path.exists() or audio_path.stat().st_size == 0:
                raise FileNotFoundError(f"Missing or empty WAV for {item_id}: {audio_path}")
            combined = dict(row)
            # The combined metadata lives in a different directory than each
            # voice-specific metadata file.  Store an absolute source path here
            # so the standard formatter resolves it correctly, then lets that
            # formatter normalize the emitted Qwen JSONL path back to repo-relative.
            combined["audio_path"] = str(audio_path.resolve())
            rows.append(combined)
            seen_ids.add(item_id)
    summary = {
        "total_rows": len(rows),
        "split_counts": dict(Counter(str(row["split"]) for row in rows)),
        "voice_counts": dict(Counter(str(row["voice_id"]) for row in rows)),
        "pair_counts": dict(Counter(str(row["pair_id"]) for row in rows)),
        "audio_validation_status_counts": dict(Counter(str(row["audio_validation_status"]) for row in rows)),
    }
    if summary["split_counts"] != {"train": 1452, "dev": 264}:
        raise ValueError(f"Unexpected combined split counts: {summary['split_counts']}")
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--amy", type=Path, default=DEFAULT_AMY)
    parser.add_argument("--lessac", type=Path, default=DEFAULT_LESSAC)
    parser.add_argument("--ryan", type=Path, default=DEFAULT_RYAN)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    rows, summary = combine([args.amy, args.lessac, args.ryan])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = args.output_dir / "metadata.jsonl"
    write_jsonl(metadata_path, rows)
    format_summary = format_qwen_sft_dataset(
        metadata_path=metadata_path,
        output_dir=args.output_dir / "formatted",
    )
    write_json(args.output_dir / "dataset_summary.json", {
        **summary,
        "source_metadata_paths": [str(args.amy), str(args.lessac), str(args.ryan)],
        "formatted_output_dir": str(args.output_dir / "formatted"),
        "format_summary": format_summary,
    })
    print(f"Wrote {len(rows)} combined metadata rows to {metadata_path}")


if __name__ == "__main__":
    main()
