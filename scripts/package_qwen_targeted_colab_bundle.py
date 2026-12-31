#!/usr/bin/env python3
"""Package the current source and generated targeted data for Google Colab.

This deliberately excludes model caches, Piper weights, legacy datasets, git
history, and previous checkpoints.  The resulting archive is what the Colab
cell script expects at ``MyDrive/qwen_targeted_multivoice_colab_bundle.zip``.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPO_ROOT / "dist" / "qwen_targeted_multivoice_colab_bundle.zip"
BUNDLE_ROOT = "synthetic-phoneme-data-pipeline"
INCLUDE_PATHS = (
    Path("requirements.txt"),
    Path("configs/qwen_targeted_multivoice_full_cuda.yaml"),
    Path("scripts"),
    Path("synthetic_phoneme_pipeline"),
    Path("data/qwen_targeted_sft_v2.jsonl"),
    Path("data/qwen_targeted_sft_v2_multivoice"),
    Path("outputs/qwen_targeted_sft_v2"),
    Path("outputs/qwen_targeted_sft_v2_multivoice"),
    Path("outputs/qwen_failure_probe_288"),
    Path("outputs/qwen_subweakness_probe_120"),
    Path("outputs/qwen_multivoice_acoustic_probe"),
)


def included_files() -> list[Path]:
    files: list[Path] = []
    for relative in INCLUDE_PATHS:
        path = REPO_ROOT / relative
        if not path.exists():
            raise FileNotFoundError(f"Required Colab bundle path is missing: {relative}")
        if path.is_file():
            files.append(path)
        else:
            files.extend(
                item
                for item in path.rglob("*")
                if item.is_file()
                and "__pycache__" not in item.parts
                and item.suffix != ".pyc"
            )
    return sorted(files)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    files = included_files()
    total_bytes = sum(path.stat().st_size for path in files)
    print(f"Will package {len(files)} file(s), {total_bytes / 1024**2:.1f} MiB uncompressed.")
    if args.dry_run:
        for path in files:
            print(path.relative_to(REPO_ROOT))
        return

    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.parent / BUNDLE_ROOT
    if staging.exists():
        shutil.rmtree(staging)
    try:
        staging.mkdir(parents=True)
        for source in files:
            relative = source.relative_to(REPO_ROOT)
            destination = staging / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
        archive_base = output.with_suffix("")
        created = shutil.make_archive(
            str(archive_base),
            "zip",
            root_dir=output.parent,
            base_dir=BUNDLE_ROOT,
        )
        created_path = Path(created)
        if created_path != output:
            created_path.replace(output)
        print(f"Wrote {output} ({output.stat().st_size / 1024**2:.1f} MiB).")
    finally:
        shutil.rmtree(staging, ignore_errors=True)


if __name__ == "__main__":
    main()
