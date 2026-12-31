from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts.validate_minimal_pair_manifest import analyze_manifest, main, render_markdown


def manifest_row(
    item_id: str,
    *,
    split: str,
    pair_id: str,
    target_word: str,
    confusable_word: str,
    context_type: str = "neutral",
    sentence: str | None = None,
    is_homophone: bool = False,
) -> dict:
    sentence = sentence or f"The word is {target_word}."
    return {
        "id": item_id,
        "split": split,
        "pair_id": pair_id,
        "target_word": target_word,
        "confusable_word": confusable_word,
        "target_phonemes": ["T"],
        "confusable_phonemes": ["D"],
        "phoneme_contrast": "T/D",
        "contrast_type": "consonant",
        "contrast_position": "initial",
        "sentence": sentence,
        "context_type": context_type,
        "context_subtype": context_type,
        "template_id": "neutral_word_is",
        "target_transcript": sentence,
        "audio_path": f"outputs/test/audio/{item_id}.wav",
        "prompt_name": "exact_v1",
        "tts_backend": "piper",
        "voice_id": "en_US-amy-low",
        "generator_version": "test",
        "dataset_version": "test",
        "source": "test",
        "is_homophone": is_homophone,
        "is_accent_dependent": False,
        "notes": "test",
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class MinimalPairManifestValidatorTests(unittest.TestCase):
    def test_validator_reports_duplicates_leakage_and_quality_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "manifest.jsonl"
            rows = [
                manifest_row("train_1", split="train", pair_id="cap__cab", target_word="cap", confusable_word="cab"),
                manifest_row("train_2", split="train", pair_id="cap__cab", target_word="cap", confusable_word="cab"),
                manifest_row("test_1", split="test", pair_id="cap__cab", target_word="cap", confusable_word="cab"),
                manifest_row("bad_1", split="train", pair_id="al__el", target_word="al", confusable_word="el"),
                manifest_row("bad_2", split="train", pair_id="ann__en", target_word="ann", confusable_word="en"),
                manifest_row("bad_3", split="train", pair_id="able__anal", target_word="able", confusable_word="anal"),
                manifest_row("bad_4", split="train", pair_id="pair__pear", target_word="pair", confusable_word="pear", is_homophone=True),
            ]
            write_jsonl(path, rows)

            summary = analyze_manifest(path)

        self.assertEqual(summary["duplicate_count"], 2)
        self.assertEqual(summary["train_test_pair_overlap_count"], 1)
        self.assertGreater(summary["words_shorter_than_min_length_count"], 0)
        self.assertGreater(summary["abbreviation_or_nonstandard_count"], 0)
        self.assertGreater(summary["proper_name_count"], 0)
        self.assertGreater(summary["blocked_sensitive_word_count"], 0)
        self.assertGreater(summary["homophone_spelling_count"], 0)
        self.assertGreater(summary["flagged_example_count"], 0)

    def test_validator_writes_markdown_and_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            manifest_path = tmp / "manifest.jsonl"
            markdown_path = tmp / "report.md"
            json_path = tmp / "report.json"
            write_jsonl(
                manifest_path,
                [manifest_row("train_1", split="train", pair_id="cap__cab", target_word="cap", confusable_word="cab")],
            )

            with mock.patch(
                "sys.argv",
                [
                    "validate_minimal_pair_manifest.py",
                    "--manifest-path",
                    str(manifest_path),
                    "--output-markdown",
                    str(markdown_path),
                    "--output-json",
                    str(json_path),
                ],
            ):
                main()

            summary = json.loads(json_path.read_text(encoding="utf-8"))
            markdown = markdown_path.read_text(encoding="utf-8")

        self.assertEqual(summary["total_rows"], 1)
        self.assertEqual(summary["context_subtype_counts"], {"neutral": 1})
        self.assertIn("Minimal-Pair Manifest Validation", markdown)

    def test_fail_on_issues_exits_nonzero_only_when_requested(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest_path = Path(tmpdir) / "manifest.jsonl"
            write_jsonl(
                manifest_path,
                [manifest_row("bad_1", split="train", pair_id="al__el", target_word="al", confusable_word="el")],
            )

            with mock.patch(
                "sys.argv",
                [
                    "validate_minimal_pair_manifest.py",
                    "--manifest-path",
                    str(manifest_path),
                    "--fail-on-issues",
                ],
            ), self.assertRaises(SystemExit):
                main()

    def test_render_markdown_lists_flagged_examples(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "manifest.jsonl"
            write_jsonl(
                path,
                [manifest_row("bad_1", split="train", pair_id="able__anal", target_word="able", confusable_word="anal")],
            )

            markdown = render_markdown(analyze_manifest(path))

        self.assertIn("able__anal", markdown)
        self.assertIn("sensitive_or_adult", markdown)


if __name__ == "__main__":
    unittest.main()
