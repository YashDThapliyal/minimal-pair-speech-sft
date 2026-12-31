#!/usr/bin/env python3
"""Validate minimal-pair manifests for duplicates, leakage, and quality flags."""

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

from scripts.build_minimal_pair_benchmark_manifest import read_jsonl
from scripts.build_minimal_pair_sft_manifest import duplicate_key
from synthetic_phoneme_pipeline.io import write_json
from synthetic_phoneme_pipeline.quality_filters import (
    classify_pair,
    load_quality_config,
    read_word_list,
)


QUALITY_CATEGORIES = [
    "sensitive_or_adult",
    "proper_name",
    "abbreviation_or_nonstandard",
    "too_short",
    "homophone_spelling",
    "accent_dependent",
    "borderline_acoustic",
    "needs_review",
]


def row_quality_flags(
    row: dict[str, Any],
    *,
    blocklist_words: set[str],
    min_word_length: int,
    max_word_length: int,
) -> list[str]:
    explicit_flags = row.get("quality_flags")
    if isinstance(explicit_flags, list):
        flags = {str(flag) for flag in explicit_flags}
    else:
        flags = set()
    flags.update(
        classify_pair(
            str(row.get("target_word", "")),
            str(row.get("confusable_word", "")),
            is_homophone=bool(row.get("is_homophone", False)),
            is_accent_dependent=bool(row.get("is_accent_dependent", False)),
            config=load_quality_config(),
            blocklist_words=blocklist_words,
            min_word_length=min_word_length,
            max_word_length=max_word_length,
        )
    )
    return sorted(flags, key=lambda flag: QUALITY_CATEGORIES.index(flag) if flag in QUALITY_CATEGORIES else 999)


def analyze_manifest(
    manifest_path: Path,
    *,
    blocklist_path: Path | None = None,
    min_word_length: int = 3,
    max_word_length: int = 12,
) -> dict[str, Any]:
    rows = read_jsonl(manifest_path)
    blocklist_words = read_word_list(blocklist_path)
    split_counts = Counter(str(row.get("split", "<missing>")) for row in rows)
    context_counts = Counter(str(row.get("context_type", "<missing>")) for row in rows)
    context_subtype_counts = Counter(str(row.get("context_subtype", "<missing>")) for row in rows)
    misleading_subtype_counts = Counter(
        str(row.get("context_subtype", "<missing>"))
        for row in rows
        if row.get("context_type") == "misleading"
    )
    pair_counts = Counter(str(row.get("pair_id", "<missing>")) for row in rows)

    keys = [duplicate_key(row) for row in rows]
    duplicate_count = len(keys) - len(set(keys))

    train_rows = [row for row in rows if row.get("split") == "train"]
    test_rows = [row for row in rows if row.get("split") == "test"]
    train_keys = {duplicate_key(row) for row in train_rows}
    test_keys = {duplicate_key(row) for row in test_rows}
    train_pairs = {row.get("pair_id") for row in train_rows}
    test_pairs = {row.get("pair_id") for row in test_rows}

    flagged_examples: list[dict[str, Any]] = []
    quality_counts: Counter[str] = Counter()
    for row in rows:
        flags = row_quality_flags(
            row,
            blocklist_words=blocklist_words,
            min_word_length=min_word_length,
            max_word_length=max_word_length,
        )
        for flag in flags:
            quality_counts[flag] += 1
        if flags:
            flagged_examples.append(
                {
                    "id": row.get("id"),
                    "split": row.get("split"),
                    "pair_id": row.get("pair_id"),
                    "target_word": row.get("target_word"),
                    "confusable_word": row.get("confusable_word"),
                    "context_type": row.get("context_type"),
                    "quality_flags": flags,
                    "sentence": row.get("sentence"),
                }
            )

    issues = {
        "duplicate_count": duplicate_count,
        "train_test_exact_overlap_count": len(train_keys & test_keys),
        "train_test_pair_overlap_count": len(train_pairs & test_pairs),
        "flagged_example_count": len(flagged_examples),
        "quality_flag_counts": dict(quality_counts),
    }
    issue_count = (
        duplicate_count
        + len(train_keys & test_keys)
        + len(train_pairs & test_pairs)
        + len(flagged_examples)
    )

    return {
        "manifest_path": str(manifest_path),
        "total_rows": len(rows),
        "split_counts": dict(split_counts),
        "context_type_counts": dict(context_counts),
        "context_subtype_counts": dict(context_subtype_counts),
        "misleading_context_subtype_counts": dict(misleading_subtype_counts),
        "semantic_misleading_count": misleading_subtype_counts.get("semantic_misleading", 0),
        "generic_instructional_misleading_count": misleading_subtype_counts.get("generic_instructional", 0),
        "duplicate_count": duplicate_count,
        "train_test_exact_overlap_count": len(train_keys & test_keys),
        "train_test_pair_overlap_count": len(train_pairs & test_pairs),
        "words_shorter_than_min_length_count": quality_counts.get("too_short", 0),
        "blocked_sensitive_word_count": quality_counts.get("sensitive_or_adult", 0),
        "abbreviation_or_nonstandard_count": quality_counts.get("abbreviation_or_nonstandard", 0),
        "proper_name_count": quality_counts.get("proper_name", 0),
        "homophone_spelling_count": quality_counts.get("homophone_spelling", 0),
        "accent_dependent_count": quality_counts.get("accent_dependent", 0),
        "top_repeated_pair_ids": [
            {"pair_id": pair_id, "count": count}
            for pair_id, count in pair_counts.most_common(20)
        ],
        "flagged_examples": flagged_examples[:100],
        "flagged_example_count": len(flagged_examples),
        "issues": issues,
        "issue_count": issue_count,
        "status": "manifest_validation_only_no_audio_generated",
    }


def render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Minimal-Pair Manifest Validation",
        "",
        f"Manifest: `{summary['manifest_path']}`",
        "",
        "## Summary",
        "",
        f"- Total rows: {summary['total_rows']}",
        f"- Split counts: {summary['split_counts']}",
        f"- Context type counts: {summary['context_type_counts']}",
        f"- Context subtype counts: {summary['context_subtype_counts']}",
        f"- Semantic misleading rows: {summary['semantic_misleading_count']}",
        f"- Generic instructional misleading rows: {summary['generic_instructional_misleading_count']}",
        f"- Duplicate target/confusable/sentence/context rows: {summary['duplicate_count']}",
        f"- Train/test exact row overlap: {summary['train_test_exact_overlap_count']}",
        f"- Train/test pair overlap: {summary['train_test_pair_overlap_count']}",
        f"- Flagged examples: {summary['flagged_example_count']}",
        "",
        "## Quality Flags",
        "",
        f"- Words shorter than 3 characters: {summary['words_shorter_than_min_length_count']}",
        f"- Sensitive/adult/anatomical words: {summary['blocked_sensitive_word_count']}",
        f"- Abbreviation/nonstandard tokens: {summary['abbreviation_or_nonstandard_count']}",
        f"- Proper-name tokens: {summary['proper_name_count']}",
        f"- Homophone spelling examples: {summary['homophone_spelling_count']}",
        f"- Accent-dependent examples: {summary['accent_dependent_count']}",
        "",
        "## Top Repeated Pair IDs",
        "",
        "| Pair ID | Count |",
        "| --- | ---: |",
    ]
    for row in summary["top_repeated_pair_ids"][:20]:
        lines.append(f"| {row['pair_id']} | {row['count']} |")
    lines.extend(["", "## Examples Flagged For Review", "", "| ID | Split | Pair ID | Target | Confusable | Flags | Sentence |", "| --- | --- | --- | --- | --- | --- | --- |"])
    if summary["flagged_examples"]:
        for row in summary["flagged_examples"][:50]:
            lines.append(
                f"| {row['id']} | {row['split']} | {row['pair_id']} | {row['target_word']} | "
                f"{row['confusable_word']} | {', '.join(row['quality_flags'])} | {row['sentence']} |"
            )
    else:
        lines.append("| None |  |  |  |  |  |  |")
    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate minimal-pair manifest quality and leakage.")
    parser.add_argument("--manifest-path", type=Path, required=True)
    parser.add_argument("--blocklist-path", type=Path)
    parser.add_argument("--output-markdown", type=Path)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--min-word-length", type=int, default=3)
    parser.add_argument("--max-word-length", type=int, default=12)
    parser.add_argument("--fail-on-issues", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    summary = analyze_manifest(
        args.manifest_path,
        blocklist_path=args.blocklist_path,
        min_word_length=args.min_word_length,
        max_word_length=args.max_word_length,
    )
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output_json, summary)
    if args.output_markdown:
        args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
        args.output_markdown.write_text(render_markdown(summary) + "\n", encoding="utf-8")

    print(f"Total rows: {summary['total_rows']}")
    print(f"Split counts: {summary['split_counts']}")
    print(f"Context type counts: {summary['context_type_counts']}")
    print(f"Context subtype counts: {summary['context_subtype_counts']}")
    print(f"Duplicate count: {summary['duplicate_count']}")
    print(f"Train/test exact overlap: {summary['train_test_exact_overlap_count']}")
    print(f"Train/test pair overlap: {summary['train_test_pair_overlap_count']}")
    print(f"Flagged examples: {summary['flagged_example_count']}")

    if args.fail_on_issues and summary["issue_count"] > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
