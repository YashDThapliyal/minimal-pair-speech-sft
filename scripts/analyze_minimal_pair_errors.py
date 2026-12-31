#!/usr/bin/env python3
"""Analyze minimal-pair scored outputs across baseline models."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from synthetic_phoneme_pipeline.io import write_json


DEFAULT_METADATA_PATH = Path("outputs/minimal_pairs_100/metadata.jsonl")
DEFAULT_MARKDOWN_PATH = Path("docs/minimal_pair_100_error_analysis.md")
DEFAULT_JSON_PATH = Path("outputs/minimal_pairs_100/error_analysis_summary.json")
BREAKDOWN_FIELDS = ("context_type", "contrast_type", "contrast_position")
REQUIRED_SCORE_FIELDS = {
    "id",
    "target_word",
    "confusable_word",
    "target_transcript",
    "model_output",
    "preserved_target",
    "autocorrected",
    "ambiguous_or_extra",
    "wer",
}
FILENAME_MODEL_LABELS = {
    "openai_gpt4o_transcribe": "gpt-4o-transcribe",
    "openai_gpt4o_mini_transcribe": "gpt-4o-mini-transcribe",
    "qwen2_5_omni_3b_base": "Qwen/Qwen2.5-Omni-3B",
}
MANUAL_AUDIO_REVIEWS = {
    "actor__after": {
        "id": "mp100_0035",
        "pair_id": "actor__after",
        "target_word": "actor",
        "confusable_word": "after",
        "audio_path": "outputs/minimal_pairs_100/audio/mp100_0035.wav",
        "needs_audio_review": True,
        "quality_label": "borderline_acoustic_confusability",
        "manual_audio_review_note": (
            "Human reviewer can hear target 'actor', but the /k/ is soft; "
            "model confusion with 'after' is plausible."
        ),
        "interpretation": (
            "Do not classify actor__after as clearly invalid or as purely semantic "
            "autocorrection. Because the context is supportive, the shared failure is "
            "more likely due to acoustic confusability or TTS pronunciation softness "
            "than semantic context pressure."
        ),
    }
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing JSONL file: {path}")

    rows: list[dict[str, Any]] = []
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"Expected object row at {path}:{line_number}")
        rows.append(row)

    if not rows:
        raise ValueError(f"No rows found in {path}")
    return rows


def index_by_id(rows: list[dict[str, Any]], *, source: str) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(rows, start=1):
        item_id = row.get("id")
        if not isinstance(item_id, str) or not item_id:
            raise ValueError(f"{source} row {index} missing non-empty id")
        if item_id in indexed:
            raise ValueError(f"Duplicate id in {source}: {item_id}")
        indexed[item_id] = row
    return indexed


def sibling_summary_path(scored_output_path: Path) -> Path:
    name = scored_output_path.name
    if name.endswith("_scored_outputs.jsonl"):
        return scored_output_path.with_name(name.replace("_scored_outputs.jsonl", "_summary.json"))
    return scored_output_path.with_suffix(".summary.json")


def infer_model_label(scored_output_path: Path, rows: list[dict[str, Any]]) -> str:
    row_models = sorted(
        {
            row["model"]
            for row in rows
            if isinstance(row.get("model"), str) and row["model"].strip()
        }
    )
    if len(row_models) == 1:
        return row_models[0]

    summary_path = sibling_summary_path(scored_output_path)
    if summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            summary = {}
        model = summary.get("model")
        if isinstance(model, str) and model.strip():
            return model

    stem = scored_output_path.stem
    for fragment, label in FILENAME_MODEL_LABELS.items():
        if fragment in stem:
            return label
    return stem


def error_category(row: dict[str, Any]) -> str:
    if row.get("ambiguous_or_extra"):
        return "ambiguous"
    if row.get("autocorrected"):
        return "autocorrected_to_confusable"
    if row.get("preserved_target"):
        return "preserved"
    if row.get("is_homophone"):
        return "homophone_spelling_error"
    return "other_asr_error"


def metrics_for_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    preserved = sum(1 for row in rows if row.get("preserved_target"))
    autocorrected = sum(1 for row in rows if row.get("autocorrected"))
    ambiguous = sum(1 for row in rows if row.get("ambiguous_or_extra"))
    average_wer = sum(float(row.get("wer", 0.0)) for row in rows) / total if total else 0.0
    return {
        "total_examples": total,
        "preserved_target_count": preserved,
        "autocorrected_count": autocorrected,
        "ambiguous_or_extra_count": ambiguous,
        "minimal_pair_preservation_accuracy": preserved / total if total else 0.0,
        "autocorrection_rate": autocorrected / total if total else 0.0,
        "average_wer": round(average_wer, 4),
    }


def breakdown_for_rows(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    missing = sum(1 for row in rows if field not in row or row.get(field) in (None, ""))
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        value = str(row.get(field, "<missing>") or "<missing>")
        grouped[value].append(row)

    return {
        "field": field,
        "missing_field_count": missing,
        "groups": {
            value: metrics_for_rows(group_rows)
            for value, group_rows in sorted(grouped.items())
        },
    }


def compact_example(row: dict[str, Any], model: str) -> dict[str, Any]:
    example = {
        "model": model,
        "id": row.get("id"),
        "pair_id": row.get("pair_id"),
        "context_type": row.get("context_type"),
        "contrast_type": row.get("contrast_type"),
        "contrast_position": row.get("contrast_position"),
        "target_word": row.get("target_word"),
        "confusable_word": row.get("confusable_word"),
        "target_transcript": row.get("target_transcript"),
        "model_output": row.get("model_output"),
        "wer": row.get("wer"),
        "error_category": error_category(row),
    }
    manual_review = MANUAL_AUDIO_REVIEWS.get(str(row.get("pair_id")))
    if manual_review and row.get("id") == manual_review.get("id"):
        example.update(
            {
                "needs_audio_review": manual_review["needs_audio_review"],
                "quality_label": manual_review["quality_label"],
                "manual_audio_review_note": manual_review["manual_audio_review_note"],
            }
        )
    return example


def load_scored_model(scored_output_path: Path, metadata_by_id: dict[str, dict[str, Any]]) -> dict[str, Any]:
    rows = read_jsonl(scored_output_path)
    missing_required = sorted(
        {
            field
            for row in rows
            for field in REQUIRED_SCORE_FIELDS
            if field not in row
        }
    )
    model = infer_model_label(scored_output_path, rows)
    scored_ids = {row["id"] for row in rows if isinstance(row.get("id"), str)}
    metadata_ids = set(metadata_by_id)
    warnings: list[str] = []
    missing_ids = sorted(metadata_ids - scored_ids)
    extra_ids = sorted(scored_ids - metadata_ids)
    if missing_ids:
        warnings.append(f"{model}: scored output missing {len(missing_ids)} metadata id(s)")
    if extra_ids:
        warnings.append(f"{model}: scored output includes {len(extra_ids)} id(s) not in metadata")
    if missing_required:
        warnings.append(f"{model}: scored output missing required field(s): {', '.join(missing_required)}")

    return {
        "model": model,
        "path": str(scored_output_path),
        "rows": rows,
        "metrics": metrics_for_rows(rows),
        "breakdowns": {
            field: breakdown_for_rows(rows, field)
            for field in BREAKDOWN_FIELDS
        },
        "warnings": warnings,
    }


def top_failing_pairs(models: list[dict[str, Any]], limit: int = 10) -> list[dict[str, Any]]:
    totals: Counter[str] = Counter()
    failures: Counter[str] = Counter()
    model_failures: dict[str, set[str]] = defaultdict(set)
    for model_data in models:
        model = model_data["model"]
        for row in model_data["rows"]:
            pair_id = str(row.get("pair_id", "<missing>"))
            totals[pair_id] += 1
            if error_category(row) != "preserved":
                failures[pair_id] += 1
                model_failures[pair_id].add(model)

    ranked = sorted(
        failures,
        key=lambda pair_id: (failures[pair_id] / totals[pair_id], failures[pair_id], pair_id),
        reverse=True,
    )
    return [
        {
            "pair_id": pair_id,
            "failure_count": failures[pair_id],
            "total_model_examples": totals[pair_id],
            "failure_rate": round(failures[pair_id] / totals[pair_id], 4),
            "models_with_failures": sorted(model_failures[pair_id]),
        }
        for pair_id in ranked[:limit]
    ]


def common_other_asr_errors(models: list[dict[str, Any]], limit: int = 20) -> list[dict[str, Any]]:
    by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for model_data in models:
        for row in model_data["rows"]:
            if error_category(row) == "other_asr_error":
                by_id[row["id"]].append(compact_example(row, model_data["model"]))

    ranked = sorted(
        by_id.items(),
        key=lambda item: (len(item[1]), item[0]),
        reverse=True,
    )
    return [
        {
            "id": item_id,
            "model_count": len(examples),
            "models": [example["model"] for example in examples],
            "target_word": examples[0].get("target_word"),
            "confusable_word": examples[0].get("confusable_word"),
            "target_transcript": examples[0].get("target_transcript"),
            "examples": examples,
        }
        for item_id, examples in ranked[:limit]
    ]


def actor_after_autocorrections(models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    for model_data in models:
        for row in model_data["rows"]:
            if row.get("target_word") == "actor" and row.get("confusable_word") == "after":
                examples.append(compact_example(row, model_data["model"]))
    return examples


def build_analysis(metadata_path: Path, scored_output_paths: list[Path]) -> dict[str, Any]:
    metadata_rows = read_jsonl(metadata_path)
    metadata_by_id = index_by_id(metadata_rows, source="metadata")
    models = [
        load_scored_model(path, metadata_by_id)
        for path in scored_output_paths
    ]
    autocorrected_examples = [
        compact_example(row, model_data["model"])
        for model_data in models
        for row in model_data["rows"]
        if row.get("autocorrected")
    ]
    warnings = [
        warning
        for model_data in models
        for warning in model_data["warnings"]
    ]

    return {
        "metadata_path": str(metadata_path),
        "total_metadata_examples": len(metadata_rows),
        "models": [
            {
                "model": model_data["model"],
                "path": model_data["path"],
                "metrics": model_data["metrics"],
                "breakdowns": model_data["breakdowns"],
                "warnings": model_data["warnings"],
            }
            for model_data in models
        ],
        "top_failing_pairs": top_failing_pairs(models),
        "autocorrected_examples": autocorrected_examples,
        "common_other_asr_errors": common_other_asr_errors(models),
        "actor_after_autocorrection": actor_after_autocorrections(models),
        "manual_audio_reviews": MANUAL_AUDIO_REVIEWS,
        "warnings": warnings,
    }


def percent(value: float) -> str:
    return f"{value * 100:.1f}%"


def metric_table_row(label: str, metrics: dict[str, Any]) -> str:
    return (
        f"| {label} | {metrics['total_examples']} | "
        f"{percent(metrics['minimal_pair_preservation_accuracy'])} | "
        f"{percent(metrics['autocorrection_rate'])} | "
        f"{metrics['average_wer']:.4f} |"
    )


def overall_table_row(label: str, metrics: dict[str, Any]) -> str:
    return (
        f"| {label} | {metrics['total_examples']} | "
        f"{percent(metrics['minimal_pair_preservation_accuracy'])} | "
        f"{percent(metrics['autocorrection_rate'])} | "
        f"{metrics['ambiguous_or_extra_count']} | "
        f"{metrics['average_wer']:.4f} |"
    )


def render_breakdown_table(title: str, model: str, breakdown: dict[str, Any]) -> list[str]:
    lines = [f"### {title}: {model}", ""]
    missing_count = breakdown.get("missing_field_count", 0)
    if missing_count:
        lines.extend([f"Missing `{breakdown['field']}` in {missing_count} row(s).", ""])
    lines.extend(
        [
            "| Value | Total | Preservation Accuracy | Autocorrection Rate | Average WER |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for value, metrics in breakdown["groups"].items():
        lines.append(metric_table_row(value, metrics))
    lines.append("")
    return lines


def render_markdown(analysis: dict[str, Any]) -> str:
    lines = [
        "# Minimal-Pair 100 Error Analysis",
        "",
        "## Interpretation",
        "",
        "The 100-sample benchmark is harder than the 10-sample benchmark. All models preserve target words only around 64-69%. Direct autocorrection to the paired confusable word is rare at 1%. Most failures are likely other ASR or exact-preservation errors. Qwen has highest preservation but worst WER, so SFT should track both preservation and WER.",
        "",
    ]
    if analysis["warnings"]:
        lines.extend(["## Data Warnings", ""])
        for warning in analysis["warnings"]:
            lines.append(f"- {warning}")
        lines.append("")

    lines.extend(
        [
            "## Overall Model Comparison",
            "",
            "| Model | Total | Preservation Accuracy | Autocorrection Rate | Ambiguous/Extra | Average WER |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for model_data in analysis["models"]:
        lines.append(overall_table_row(model_data["model"], model_data["metrics"]))
    lines.append("")

    for field, title in [
        ("context_type", "Breakdown by Context Type"),
        ("contrast_type", "Breakdown by Contrast Type"),
        ("contrast_position", "Breakdown by Contrast Position"),
    ]:
        lines.extend([f"## {title}", ""])
        for model_data in analysis["models"]:
            lines.extend(render_breakdown_table(title, model_data["model"], model_data["breakdowns"][field]))

    lines.extend(
        [
            "## Top Failing Pair IDs",
            "",
            "| Pair ID | Failures | Total Model Examples | Failure Rate | Models With Failures |",
            "| --- | ---: | ---: | ---: | --- |",
        ]
    )
    for row in analysis["top_failing_pairs"]:
        lines.append(
            f"| {row['pair_id']} | {row['failure_count']} | {row['total_model_examples']} | "
            f"{percent(row['failure_rate'])} | {', '.join(row['models_with_failures'])} |"
        )
    lines.append("")

    lines.extend(
        [
            "## Autocorrected Examples",
            "",
            "| Model | ID | Target | Confusable | Target Transcript | Model Output |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    if analysis["autocorrected_examples"]:
        for example in analysis["autocorrected_examples"]:
            lines.append(
                f"| {example['model']} | {example['id']} | {example['target_word']} | "
                f"{example['confusable_word']} | {example['target_transcript']} | {example['model_output']} |"
            )
    else:
        lines.append("| None |  |  |  |  |  |")
    lines.append("")

    lines.extend(
        [
            "## Common Other ASR Errors",
            "",
            "| ID | Model Count | Models | Target | Confusable | Target Transcript | Example Outputs |",
            "| --- | ---: | --- | --- | --- | --- | --- |",
        ]
    )
    for row in analysis["common_other_asr_errors"]:
        outputs = "; ".join(
            f"{example['model']}: {example['model_output']}"
            for example in row["examples"]
        )
        lines.append(
            f"| {row['id']} | {row['model_count']} | {', '.join(row['models'])} | "
            f"{row['target_word']} | {row['confusable_word']} | {row['target_transcript']} | {outputs} |"
        )
    lines.append("")

    lines.extend(
        [
            "## Shared Actor -> After Autocorrection",
            "",
            "Manual audio review of `outputs/minimal_pairs_100/audio/mp100_0035.wav`: the intended word `actor` is audible, but the `/k/` sound is relatively soft, so confusion with `after` is plausible. This should not be classified as a clearly invalid sample or as purely semantic autocorrection. Because the context is supportive, the shared failure is more likely due to acoustic confusability or TTS pronunciation softness than semantic context pressure. This supports adding audio/pair-quality flags before using examples for SFT.",
            "",
            "| Model | ID | Context | Target Transcript | Model Output | Category | WER |",
            "| --- | --- | --- | --- | --- | --- | ---: |",
        ]
    )
    actor_examples = analysis["actor_after_autocorrection"]
    if actor_examples:
        for example in actor_examples:
            lines.append(
                f"| {example['model']} | {example['id']} | {example['context_type']} | "
                f"{example['target_transcript']} | {example['model_output']} | "
                f"{example['error_category']} | {float(example.get('wer') or 0.0):.4f} |"
            )
    else:
        lines.append("| Not found |  |  |  |  |  |  |")
    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze minimal-pair scored-output errors across models.",
    )
    parser.add_argument("--metadata-path", type=Path, default=DEFAULT_METADATA_PATH)
    parser.add_argument(
        "--scored-output",
        type=Path,
        action="append",
        required=True,
        help="Path to a scored_outputs JSONL file. May be repeated.",
    )
    parser.add_argument("--output-markdown", type=Path, default=DEFAULT_MARKDOWN_PATH)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_JSON_PATH)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    analysis = build_analysis(args.metadata_path, args.scored_output)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output_json, analysis)

    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.write_text(render_markdown(analysis) + "\n", encoding="utf-8")

    print(f"Wrote markdown report to {args.output_markdown}")
    print(f"Wrote JSON summary to {args.output_json}")


if __name__ == "__main__":
    main()
