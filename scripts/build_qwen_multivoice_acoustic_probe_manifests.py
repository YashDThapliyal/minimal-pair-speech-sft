#!/usr/bin/env python3
"""Prepare new-speaker copies of the acoustic-control subset of probe 2."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from synthetic_phoneme_pipeline.io import write_json, write_jsonl


DEFAULT_SOURCE = Path("data/qwen_subweakness_probe_120.jsonl")
DEFAULT_OUTPUT_DIR = Path("data/qwen_multivoice_acoustic_probe")
TARGET_PAIRS = {"cab__cap", "pen__pin"}
VOICE_IDS = ("en_US-lessac-medium", "en_US-ryan-high")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_rows(source_rows: list[dict[str, Any]], voice_id: str) -> list[dict[str, Any]]:
    voice_tag = voice_id.removeprefix("en_US-").replace("-", "_")
    selected = [row for row in source_rows if row["pair_id"] in TARGET_PAIRS]
    if len(selected) != 48:
        raise ValueError(f"Expected 48 acoustic-control rows, found {len(selected)}")
    rows: list[dict[str, Any]] = []
    for index, row in enumerate(selected, start=1):
        item_id = f"mv_{voice_tag}_{index:04d}"
        rows.append({
            **row,
            "id": item_id,
            "split": "probe_multivoice",
            "audio_path": f"outputs/qwen_multivoice_acoustic_probe/{voice_tag}/audio/{item_id}.wav",
            "voice_id": voice_id,
            "generator_version": "multivoice_acoustic_probe_manifest_v1",
            "dataset_version": "qwen_multivoice_acoustic_probe_v1",
            "notes": "held_out_multivoice_acoustic_control; do not use for SFT training",
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    source_rows = read_jsonl(args.source)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Any] = {}
    for voice_id in VOICE_IDS:
        rows = build_rows(source_rows, voice_id)
        voice_tag = voice_id.removeprefix("en_US-").replace("-", "_")
        path = args.output_dir / f"{voice_tag}.jsonl"
        write_jsonl(path, rows)
        outputs[voice_id] = {
            "manifest_path": str(path),
            "num_examples": len(rows),
            "pair_counts": dict(Counter(row["pair_id"] for row in rows)),
        }
    summary_path = args.output_dir / "summary.json"
    write_json(summary_path, {
        "source": str(args.source),
        "target_pairs": sorted(TARGET_PAIRS),
        "new_voice_outputs": outputs,
        "existing_amy_control_metadata": "outputs/qwen_subweakness_probe_120/metadata.jsonl",
        "status": "manifest_only_no_audio_generated",
    })
    print(f"Wrote {len(VOICE_IDS)} manifests to {args.output_dir}")


if __name__ == "__main__":
    main()
