from __future__ import annotations

import json
import re
import string
import tempfile
import unittest
from pathlib import Path

from scripts.analyze_minimal_pair_errors import (
    build_analysis,
    infer_model_label,
    render_markdown,
)


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def metadata_rows() -> list[dict]:
    return [
        {
            "id": "ex_0001",
            "pair_id": "actor__after",
            "target_word": "actor",
            "confusable_word": "after",
            "target_transcript": "Actor is the word I heard.",
            "context_type": "supportive",
            "contrast_type": "consonant",
            "contrast_position": "medial",
        },
        {
            "id": "ex_0002",
            "pair_id": "cap__cab",
            "target_word": "cap",
            "confusable_word": "cab",
            "target_transcript": "The word is cap.",
            "context_type": "neutral",
            "contrast_type": "consonant",
            "contrast_position": "final",
        },
        {
            "id": "ex_0003",
            "pair_id": "ship__sheep",
            "target_word": "ship",
            "confusable_word": "sheep",
            "target_transcript": "The ship stood in the field.",
            "context_type": "misleading",
            "contrast_type": "vowel",
            "contrast_position": "medial",
        },
    ]


def scored_rows(model_outputs: list[str]) -> list[dict]:
    rows = []
    for metadata, output in zip(metadata_rows(), model_outputs):
        translator = str.maketrans({char: " " for char in string.punctuation})
        output_tokens = set(re.findall(r"[a-z0-9]+", output.lower().translate(translator)))
        target_present = metadata["target_word"] in output_tokens
        confusable_present = metadata["confusable_word"] in output_tokens
        rows.append(
            {
                **metadata,
                "model_output": output,
                "preserved_target": target_present,
                "autocorrected": confusable_present and not target_present,
                "ambiguous_or_extra": target_present and confusable_present,
                "wer": 0.0 if target_present else 0.5,
            }
        )
    return rows


class MinimalPairErrorAnalysisTests(unittest.TestCase):
    def test_infer_model_label_from_sibling_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            scored_path = tmp / "example_scored_outputs.jsonl"
            summary_path = tmp / "example_summary.json"
            write_jsonl(scored_path, scored_rows(["after is the word i heard", "The word is cap.", "ship"]))
            write_json(summary_path, {"model": "example-model"})

            model = infer_model_label(scored_path, scored_rows(["after is the word i heard", "The word is cap.", "ship"]))

        self.assertEqual(model, "example-model")

    def test_build_analysis_computes_overall_and_breakdowns(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            metadata_path = tmp / "metadata.jsonl"
            scored_a = tmp / "model_a_scored_outputs.jsonl"
            summary_a = tmp / "model_a_summary.json"
            write_jsonl(metadata_path, metadata_rows())
            write_jsonl(
                scored_a,
                scored_rows([
                    "after is the word i heard",
                    "The word is cap.",
                    "The sheep stood in the field.",
                ]),
            )
            write_json(summary_a, {"model": "model-a"})

            analysis = build_analysis(metadata_path, [scored_a])

        model = analysis["models"][0]
        self.assertEqual(model["model"], "model-a")
        self.assertEqual(model["metrics"]["total_examples"], 3)
        self.assertEqual(model["metrics"]["preserved_target_count"], 1)
        self.assertEqual(model["metrics"]["autocorrected_count"], 2)
        self.assertIn("supportive", model["breakdowns"]["context_type"]["groups"])
        self.assertEqual(len(analysis["autocorrected_examples"]), 2)
        self.assertEqual(len(analysis["actor_after_autocorrection"]), 1)
        self.assertIn("actor__after", analysis["manual_audio_reviews"])
        self.assertTrue(analysis["manual_audio_reviews"]["actor__after"]["needs_audio_review"])
        self.assertEqual(
            analysis["manual_audio_reviews"]["actor__after"]["quality_label"],
            "borderline_acoustic_confusability",
        )

    def test_common_other_asr_errors_are_grouped_across_models(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            metadata_path = tmp / "metadata.jsonl"
            scored_a = tmp / "a_scored_outputs.jsonl"
            scored_b = tmp / "b_scored_outputs.jsonl"
            write_jsonl(metadata_path, metadata_rows())
            write_jsonl(scored_a, scored_rows(["actor is the word i heard", "The word is hat.", "ship"]))
            write_jsonl(scored_b, scored_rows(["actor is the word i heard", "The word is hat.", "ship"]))
            write_json(tmp / "a_summary.json", {"model": "model-a"})
            write_json(tmp / "b_summary.json", {"model": "model-b"})

            analysis = build_analysis(metadata_path, [scored_a, scored_b])

        common = analysis["common_other_asr_errors"]
        self.assertEqual(common[0]["id"], "ex_0002")
        self.assertEqual(common[0]["model_count"], 2)

    def test_missing_breakdown_field_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            metadata_path = tmp / "metadata.jsonl"
            scored_path = tmp / "missing_scored_outputs.jsonl"
            rows = scored_rows(["actor is the word i heard", "The word is cap.", "ship"])
            del rows[0]["context_type"]
            write_jsonl(metadata_path, metadata_rows())
            write_jsonl(scored_path, rows)
            write_json(tmp / "missing_summary.json", {"model": "missing-model"})

            analysis = build_analysis(metadata_path, [scored_path])
            markdown = render_markdown(analysis)

        self.assertIn("missing-model", markdown)
        self.assertIn("Missing `context_type` in 1 row(s).", markdown)

    def test_render_markdown_contains_required_sections(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            metadata_path = tmp / "metadata.jsonl"
            scored_path = tmp / "openai_gpt4o_transcribe_scored_outputs.jsonl"
            write_jsonl(metadata_path, metadata_rows())
            write_jsonl(scored_path, scored_rows(["after is the word i heard", "The word is cap.", "ship"]))

            analysis = build_analysis(metadata_path, [scored_path])
            markdown = render_markdown(analysis)
            manual_reviews_json = json.dumps(analysis["manual_audio_reviews"])

        self.assertIn("Overall Model Comparison", markdown)
        self.assertIn("Breakdown by Context Type", markdown)
        self.assertIn("Top Failing Pair IDs", markdown)
        self.assertIn("Autocorrected Examples", markdown)
        self.assertIn("Common Other ASR Errors", markdown)
        self.assertIn("Shared Actor -> After Autocorrection", markdown)
        self.assertIn("Manual audio review", markdown)
        self.assertIn("borderline", manual_reviews_json)


if __name__ == "__main__":
    unittest.main()
