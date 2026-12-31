#!/usr/bin/env python3
"""Make speaker-diverse copies of the vetted targeted SFT v2 manifest.

The text/split assignment is unchanged: only speaker and audio identity vary.
This preserves sentence-level train/dev separation while adding acoustic
variation for the speaker-conditional failures found in the multivoice probe.
"""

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


DEFAULT_SOURCE = Path("data/qwen_targeted_sft_v2.jsonl")
DEFAULT_OUTPUT_DIR = Path("data/qwen_targeted_sft_v2_multivoice")
VOICE_IDS = ("en_US-lessac-medium", "en_US-ryan-high")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_rows(source_rows: list[dict[str, Any]], voice_id: str) -> list[dict[str, Any]]:
    tag = voice_id.removeprefix("en_US-").replace("-", "_")
    counters: Counter[str] = Counter()
    rows: list[dict[str, Any]] = []
    for source in source_rows:
        split = str(source["split"])
        counters[split] += 1
        item_id = f"target_v2_{tag}_{split}_{counters[split]:04d}"
        rows.append({
            **source,
            "id": item_id,
            "audio_path": f"outputs/qwen_targeted_sft_v2_multivoice/{tag}/audio/{item_id}.wav",
            "voice_id": voice_id,
            "generator_version": "targeted_sft_multivoice_manifest_v1",
            "dataset_version": "qwen_targeted_sft_v2_multivoice",
            "notes": "targeted intervention; semantic context favors confusable word; speaker-diverse copy",
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    source_rows = read_jsonl(args.source)
    if Counter(row["split"] for row in source_rows) != {"train": 484, "dev": 88}:
        raise ValueError("Source must be the vetted 484-train/88-dev targeted v2 manifest")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Any] = {}
    for voice_id in VOICE_IDS:
        tag = voice_id.removeprefix("en_US-").replace("-", "_")
        rows = build_rows(source_rows, voice_id)
        path = args.output_dir / f"{tag}.jsonl"
        write_jsonl(path, rows)
        outputs[voice_id] = {
            "manifest_path": str(path),
            "num_examples": len(rows),
            "split_counts": dict(Counter(row["split"] for row in rows)),
        }
    write_json(args.output_dir / "summary.json", {
        "source": str(args.source),
        "new_voice_outputs": outputs,
        "existing_amy_metadata": "outputs/qwen_targeted_sft_v2/metadata.jsonl",
        "combined_expected_counts": {"train": 1452, "dev": 264},
        "status": "manifest_only_no_audio_generated",
    })
    print(f"Wrote {len(VOICE_IDS)} manifests to {args.output_dir}")


if __name__ == "__main__":
    main()
