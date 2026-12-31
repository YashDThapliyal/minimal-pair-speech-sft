#!/usr/bin/env python3
"""Score model outputs for the minimal-pair preservation benchmark."""

from __future__ import annotations

import argparse
import json
import re
import string
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from synthetic_phoneme_pipeline.io import write_json, write_jsonl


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
        raise ValueError(f"No JSONL records found: {path}")
    return records


def normalized_tokens(text: str) -> list[str]:
    translator = str.maketrans({char: " " for char in string.punctuation})
    normalized = text.lower().translate(translator)
    return re.findall(r"[a-z0-9]+", normalized)


def contains_word(text: str, word: str) -> bool:
    return word.lower() in set(normalized_tokens(text))


def token_wer(reference: str, hypothesis: str) -> float:
    reference_tokens = normalized_tokens(reference)
    hypothesis_tokens = normalized_tokens(hypothesis)
    if not reference_tokens:
        return 0.0 if not hypothesis_tokens else 1.0

    previous = list(range(len(hypothesis_tokens) + 1))
    for i, reference_token in enumerate(reference_tokens, start=1):
        current = [i]
        for j, hypothesis_token in enumerate(hypothesis_tokens, start=1):
            substitution_cost = 0 if reference_token == hypothesis_token else 1
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + substitution_cost,
                )
            )
        previous = current
    return previous[-1] / len(reference_tokens)


def index_by_id(records: list[dict[str, Any]], *, source: str) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for index, record in enumerate(records, start=1):
        item_id = record.get("id")
        if not isinstance(item_id, str) or not item_id:
            raise ValueError(f"{source} row {index} missing non-empty string id")
        if item_id in indexed:
            raise ValueError(f"Duplicate id in {source}: {item_id}")
        indexed[item_id] = record
    return indexed


def score_predictions(
    metadata_records: list[dict[str, Any]],
    prediction_records: list[dict[str, Any]],
    *,
    allow_prediction_subset: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    metadata_by_id = index_by_id(metadata_records, source="metadata")
    predictions_by_id = index_by_id(prediction_records, source="predictions")

    extra_ids = sorted(set(predictions_by_id) - set(metadata_by_id))
    if extra_ids and allow_prediction_subset:
        raise ValueError(f"Prediction id(s) not found in metadata: {', '.join(extra_ids)}")

    if allow_prediction_subset:
        metadata_to_score = {
            item_id: metadata_by_id[item_id]
            for item_id in metadata_by_id
            if item_id in predictions_by_id
        }
    else:
        missing_ids = sorted(set(metadata_by_id) - set(predictions_by_id))
        if missing_ids:
            raise ValueError(f"Missing prediction(s) for id(s): {', '.join(missing_ids)}")
        metadata_to_score = metadata_by_id

    scored_records: list[dict[str, Any]] = []
    for item_id, metadata in metadata_to_score.items():
        prediction = predictions_by_id[item_id]
        model_output = prediction.get("model_output", prediction.get("prediction"))
        if not isinstance(model_output, str):
            raise ValueError(
                f"Prediction for {item_id} missing string model_output or prediction"
            )

        target_word = metadata["target_word"]
        confusable_word = metadata["confusable_word"]
        target_present = contains_word(model_output, target_word)
        confusable_present = contains_word(model_output, confusable_word)
        preserved_target = target_present
        autocorrected = confusable_present and not target_present
        ambiguous_or_extra = target_present and confusable_present
        wer = token_wer(metadata["target_transcript"], model_output)

        scored_records.append(
            {
                **metadata,
                "model_output": model_output,
                "normalized_model_output_tokens": normalized_tokens(model_output),
                "target_present": target_present,
                "confusable_present": confusable_present,
                "preserved_target": preserved_target,
                "autocorrected": autocorrected,
                "ambiguous_or_extra": ambiguous_or_extra,
                "wer": round(wer, 4),
            }
        )

    total = len(scored_records)
    preserved_count = sum(1 for record in scored_records if record["preserved_target"])
    autocorrected_count = sum(1 for record in scored_records if record["autocorrected"])
    ambiguous_count = sum(1 for record in scored_records if record["ambiguous_or_extra"])
    average_wer = sum(record["wer"] for record in scored_records) / total if total else 0.0
    model_names = sorted(
        {
            record["model"]
            for record in prediction_records
            if isinstance(record.get("model"), str) and record["model"]
        }
    )
    autocorrected_examples = [
        {
            "id": record["id"],
            "target_word": record["target_word"],
            "confusable_word": record["confusable_word"],
            "model_output": record["model_output"],
        }
        for record in scored_records
        if record["autocorrected"]
    ]

    summary = {
        "model": model_names[0] if len(model_names) == 1 else None,
        "models": model_names,
        "total_examples": total,
        "num_metadata_rows": len(metadata_records),
        "num_prediction_rows": len(prediction_records),
        "num_scored_rows": total,
        "allow_prediction_subset": allow_prediction_subset,
        "preserved_target_count": preserved_count,
        "autocorrected_count": autocorrected_count,
        "ambiguous_or_extra_count": ambiguous_count,
        "minimal_pair_preservation_accuracy": preserved_count / total if total else 0.0,
        "autocorrection_rate": autocorrected_count / total if total else 0.0,
        "average_wer": round(average_wer, 4),
        "extra_prediction_count": len(extra_ids),
        "autocorrected_examples": autocorrected_examples,
    }
    return scored_records, summary


def print_summary(summary: dict[str, Any]) -> None:
    total = summary["total_examples"]
    preserved = summary["preserved_target_count"]
    autocorrected = summary["autocorrected_count"]
    ambiguous = summary["ambiguous_or_extra_count"]
    preservation_pct = summary["minimal_pair_preservation_accuracy"] * 100
    autocorrection_pct = summary["autocorrection_rate"] * 100

    print(f"Total examples: {total}")
    print(
        "Minimal Pair Preservation Accuracy: "
        f"{preserved} / {total} = {preservation_pct:.1f}%"
    )
    print(f"Autocorrection Rate: {autocorrected} / {total} = {autocorrection_pct:.1f}%")
    print(f"Ambiguous or Extra: {ambiguous} / {total}")
    print(f"Average WER: {summary['average_wer']:.4f}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate minimal-pair preservation from model prediction JSONL.",
    )
    parser.add_argument(
        "--metadata",
        "--metadata-path",
        dest="metadata",
        type=Path,
        default=Path("outputs/minimal_pairs_10/metadata.jsonl"),
    )
    parser.add_argument(
        "--predictions",
        "--predictions-path",
        dest="predictions",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--output",
        "--output-path",
        "--scored-output-path",
        dest="output",
        type=Path,
        default=Path("outputs/minimal_pairs_10/scored_outputs.jsonl"),
    )
    parser.add_argument(
        "--summary",
        "--summary-path",
        "--summary-output-path",
        dest="summary",
        type=Path,
        default=Path("outputs/minimal_pairs_10/summary.json"),
    )
    parser.add_argument(
        "--allow-prediction-subset",
        action="store_true",
        help=(
            "Score only metadata rows with prediction IDs present. Prediction IDs "
            "not found in metadata still fail."
        ),
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    metadata_records = read_jsonl(args.metadata)
    prediction_records = read_jsonl(args.predictions)
    scored_records, summary = score_predictions(
        metadata_records,
        prediction_records,
        allow_prediction_subset=args.allow_prediction_subset,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, scored_records)
    write_json(args.summary, summary)
    print_summary(summary)


if __name__ == "__main__":
    main()
