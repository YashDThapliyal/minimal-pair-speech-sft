#!/usr/bin/env python3
"""Line-level audit for generated minimal-pair manifests."""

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
from synthetic_phoneme_pipeline.quality_filters import classify_pair, load_quality_config


DEFAULT_MANIFEST_PATH = Path("data/minimal_pairs_sft_1000.jsonl")
DEFAULT_MARKDOWN_PATH = Path("docs/minimal_pairs_sft_1000_line_audit.md")
DEFAULT_JSON_PATH = Path("data/minimal_pairs_sft_1000_line_audit.json")
REPEATED_PAIR_REVIEW_THRESHOLD = 12
GENERIC_MISLEADING_TEMPLATE_NOTE = "generic_misleading_template"


def recommended_action_for_reason(reason: str) -> str:
    if reason in {
        "sensitive_or_adult",
        "proper_name",
        "abbreviation_or_nonstandard",
        "too_short",
        "homophone_spelling",
        "accent_dependent",
        "borderline_acoustic",
        "needs_review",
    }:
        return "exclude_from_default_core_manifest"
    if reason == "repeated_pair_id":
        return "reduce_pair_repetition_or_cap_examples_per_pair"
    return "review_before_audio_generation"


def row_reasons(row: dict[str, Any], pair_counts: Counter[str]) -> list[str]:
    reasons = classify_pair(
        str(row.get("target_word", "")),
        str(row.get("confusable_word", "")),
        is_homophone=bool(row.get("is_homophone", False)),
        is_accent_dependent=bool(row.get("is_accent_dependent", False)),
        config=load_quality_config(),
    )
    if pair_counts[str(row.get("pair_id", ""))] > REPEATED_PAIR_REVIEW_THRESHOLD:
        reasons.append("repeated_pair_id")
    return sorted(set(reasons))


def audit_manifest(manifest_path: Path) -> dict[str, Any]:
    rows = read_jsonl(manifest_path)
    pair_counts = Counter(str(row.get("pair_id", "")) for row in rows)
    context_subtype_counts = Counter(str(row.get("context_subtype", "<missing>")) for row in rows)
    misleading_subtype_counts = Counter(
        str(row.get("context_subtype", "<missing>"))
        for row in rows
        if row.get("context_type") == "misleading"
    )
    seen_keys: set[tuple[str, str, str, str]] = set()
    duplicate_keys: set[tuple[str, str, str, str]] = set()
    flagged_rows: list[dict[str, Any]] = []
    reason_counts: Counter[str] = Counter()

    for line_number, row in enumerate(rows, start=1):
        key = duplicate_key(row)
        if key in seen_keys:
            duplicate_keys.add(key)
        seen_keys.add(key)

        reasons = row_reasons(row, pair_counts)
        if not reasons:
            continue
        reason_counts.update(reasons)
        recommended_actions = sorted({recommended_action_for_reason(reason) for reason in reasons})
        flagged_rows.append(
            {
                "line_number": line_number,
                "id": row.get("id"),
                "split": row.get("split"),
                "pair_id": row.get("pair_id"),
                "target_word": row.get("target_word"),
                "confusable_word": row.get("confusable_word"),
                "sentence": row.get("sentence"),
                "context_type": row.get("context_type"),
                "reason": "; ".join(reasons),
                "reasons": reasons,
                "recommended_action": "; ".join(recommended_actions),
                "recommended_actions": recommended_actions,
            }
        )

    return {
        "manifest_path": str(manifest_path),
        "rows_inspected": len(rows),
        "flagged_row_count": len(flagged_rows),
        "reason_counts": dict(reason_counts),
        "context_subtype_counts": dict(context_subtype_counts),
        "misleading_context_subtype_counts": dict(misleading_subtype_counts),
        "generic_instructional_misleading_count": misleading_subtype_counts.get("generic_instructional", 0),
        "semantic_misleading_count": misleading_subtype_counts.get("semantic_misleading", 0),
        "duplicate_target_confusable_sentence_context_count": len(duplicate_keys),
        "top_repeated_pair_ids": [
            {"pair_id": pair_id, "count": count}
            for pair_id, count in pair_counts.most_common(20)
        ],
        "flagged_rows": flagged_rows,
        "status": "line_audit_only_no_audio_generated",
    }


def render_markdown(audit: dict[str, Any]) -> str:
    lines = [
        "# Minimal-Pair SFT 1000 Line Audit",
        "",
        f"Manifest: `{audit['manifest_path']}`",
        "",
        "## Summary",
        "",
        f"- Rows inspected: {audit['rows_inspected']}",
        f"- Flagged rows: {audit['flagged_row_count']}",
        f"- Duplicate target/confusable/sentence/context rows: {audit['duplicate_target_confusable_sentence_context_count']}",
        f"- Semantic misleading rows: {audit['semantic_misleading_count']}",
        f"- Generic instructional misleading rows: {audit['generic_instructional_misleading_count']}",
        f"- Status: `{audit['status']}`",
        "",
        "## Context Subtype Counts",
        "",
        "| Context Subtype | Count |",
        "| --- | ---: |",
    ]
    for subtype, count in sorted(audit["context_subtype_counts"].items(), key=lambda item: (-item[1], item[0])):
        lines.append(f"| {subtype} | {count} |")
    lines.extend(
        [
            "",
            "Generic instructional misleading rows are retained as contrast/instructional examples, but they are not counted as true semantic-context pressure. They are reported separately from hard dataset-quality flags.",
            "",
            "## Reason Counts",
            "",
            "| Reason | Count |",
            "| --- | ---: |",
        ]
    )
    for reason, count in sorted(audit["reason_counts"].items(), key=lambda item: (-item[1], item[0])):
        lines.append(f"| {reason} | {count} |")

    lines.extend(
        [
            "",
            "## Top Repeated Pair IDs",
            "",
            "| Pair ID | Count |",
            "| --- | ---: |",
        ]
    )
    for row in audit["top_repeated_pair_ids"]:
        lines.append(f"| {row['pair_id']} | {row['count']} |")

    lines.extend(
        [
            "",
            "## Flagged Rows",
            "",
            "| Line | ID | Split | Pair ID | Target | Confusable | Context | Reason | Recommended Action | Sentence |",
            "| ---: | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    if audit["flagged_rows"]:
        for row in audit["flagged_rows"]:
            lines.append(
                f"| {row['line_number']} | {row['id']} | {row['split']} | {row['pair_id']} | "
                f"{row['target_word']} | {row['confusable_word']} | {row['context_type']} | "
                f"{row['reason']} | {row['recommended_action']} | {row['sentence']} |"
            )
    else:
        lines.append("|  | None |  |  |  |  |  |  |  |  |")
    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Audit every generated minimal-pair manifest row.")
    parser.add_argument("--manifest-path", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--output-markdown", type=Path, default=DEFAULT_MARKDOWN_PATH)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_JSON_PATH)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    audit = audit_manifest(args.manifest_path)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output_json, audit)
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.write_text(render_markdown(audit) + "\n", encoding="utf-8")

    print(f"Rows inspected: {audit['rows_inspected']}")
    print(f"Flagged rows: {audit['flagged_row_count']}")
    print(f"Wrote markdown audit to {args.output_markdown}")
    print(f"Wrote JSON audit to {args.output_json}")


if __name__ == "__main__":
    main()
