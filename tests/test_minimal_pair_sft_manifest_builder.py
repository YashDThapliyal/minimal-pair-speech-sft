from __future__ import annotations

import io
import json
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from scripts.build_minimal_pair_benchmark_manifest import REQUIRED_MANIFEST_FIELDS
from scripts.build_minimal_pair_sft_manifest import (
    DEFAULT_MAX_EXAMPLES_PER_PAIR,
    build_sft_manifest,
    split_counts,
    templates_for_context,
    valid_candidates,
)


FIXTURES = Path(__file__).parent / "fixtures"
CANDIDATES_FIXTURE = FIXTURES / "candidate_pairs_tiny.jsonl"


class MinimalPairSftManifestBuilderTests(unittest.TestCase):
    def test_split_counts_default_to_800_100_100_for_1000(self) -> None:
        self.assertEqual(split_counts(1000), {"train": 800, "dev": 100, "test": 100})
        self.assertEqual(sum(split_counts(41).values()), 41)

    def test_build_sft_manifest_creates_requested_rows_when_enough_combinations_exist(self) -> None:
        rows, summary = build_sft_manifest(CANDIDATES_FIXTURE, num_examples=40, seed=13)

        self.assertEqual(len(rows), 40)
        self.assertEqual(summary["total_rows"], 40)
        self.assertEqual(summary["duplicate_count"], 0)

    def test_split_counts_are_correct(self) -> None:
        rows, summary = build_sft_manifest(CANDIDATES_FIXTURE, num_examples=40, seed=13)

        self.assertEqual(Counter(row["split"] for row in rows), Counter({"train": 32, "dev": 4, "test": 4}))
        self.assertEqual(summary["split_counts"], {"train": 32, "dev": 4, "test": 4})
        self.assertEqual(rows[0]["id"], "sft_train_0001")
        self.assertTrue(any(row["id"] == "sft_dev_0001" for row in rows))
        self.assertTrue(any(row["id"] == "sft_test_0001" for row in rows))

    def test_context_distribution_is_approximately_correct(self) -> None:
        rows, summary = build_sft_manifest(CANDIDATES_FIXTURE, num_examples=40, seed=13)

        self.assertEqual(Counter(row["context_type"] for row in rows), Counter(summary["context_type_counts"]))
        self.assertEqual(sum(summary["context_type_counts"].values()), 40)
        self.assertGreaterEqual(summary["context_type_counts"]["neutral"], 10)
        self.assertGreaterEqual(summary["context_type_counts"]["supportive"], 10)
        self.assertGreaterEqual(summary["context_type_counts"]["misleading"], 10)
        self.assertGreaterEqual(summary["context_type_counts"]["word_isolated"], 4)

    def test_required_fields_and_defaults_are_present(self) -> None:
        rows, _summary = build_sft_manifest(CANDIDATES_FIXTURE, num_examples=10, seed=13)
        row = rows[0]

        self.assertEqual(set(row), REQUIRED_MANIFEST_FIELDS)
        self.assertEqual(row["prompt_name"], "exact_v1")
        self.assertEqual(row["tts_backend"], "piper")
        self.assertEqual(row["generator_version"], "phase3e_sft_manifest_v1")
        self.assertEqual(row["dataset_version"], "minimal_pairs_sft_1000_v1")
        self.assertIn("context_subtype", row)
        self.assertTrue(row["audio_path"].startswith("outputs/minimal_pairs_sft_1000/audio/"))
        self.assertEqual(row["target_transcript"], row["sentence"])

    def test_misleading_templates_have_context_subtypes(self) -> None:
        semantic_templates = templates_for_context("bait", "bat", "misleading")
        generic_templates = templates_for_context("absence", "absent", "misleading")

        self.assertEqual(semantic_templates[0][3], "semantic_misleading")
        self.assertTrue(all(template[3] == "generic_instructional" for template in generic_templates))

    def test_no_duplicate_target_confusable_sentence_context_rows(self) -> None:
        rows, _summary = build_sft_manifest(CANDIDATES_FIXTURE, num_examples=40, seed=13)
        keys = {
            (row["target_word"], row["confusable_word"], row["sentence"], row["context_type"])
            for row in rows
        }

        self.assertEqual(len(keys), len(rows))

    def test_seed_is_deterministic(self) -> None:
        rows_a, summary_a = build_sft_manifest(CANDIDATES_FIXTURE, num_examples=40, seed=13)
        rows_b, summary_b = build_sft_manifest(CANDIDATES_FIXTURE, num_examples=40, seed=13)
        rows_c, _summary_c = build_sft_manifest(CANDIDATES_FIXTURE, num_examples=40, seed=14)

        self.assertEqual(rows_a, rows_b)
        self.assertEqual(summary_a, summary_b)
        self.assertNotEqual(rows_a, rows_c)

    def test_summary_reports_max_pair_example_count(self) -> None:
        _rows, summary = build_sft_manifest(CANDIDATES_FIXTURE, num_examples=40, seed=13)

        self.assertIn("max_pair_example_count", summary)
        self.assertGreaterEqual(summary["max_pair_example_count"], DEFAULT_MAX_EXAMPLES_PER_PAIR)

    def test_test_split_uses_held_out_pairs_when_possible(self) -> None:
        rows, _summary = build_sft_manifest(CANDIDATES_FIXTURE, num_examples=40, seed=13)
        train_pairs = {row["pair_id"] for row in rows if row["split"] == "train"}
        test_pairs = {row["pair_id"] for row in rows if row["split"] == "test"}

        self.assertFalse(train_pairs & test_pairs)

    def test_non_core_candidates_are_excluded_by_default_and_included_with_flag(self) -> None:
        non_core_candidate = {
            "pair_id": "al__el",
            "word_a": "al",
            "word_b": "el",
            "phonemes_a": ["AE1", "L"],
            "phonemes_b": ["EH1", "L"],
            "phoneme_contrast": "AE1/EH1",
            "contrast_type": "vowel",
            "contrast_position": "initial",
            "filter_status": "non_core",
            "is_homophone": False,
            "is_accent_dependent": False,
            "quality_label": "too_short",
            "quality_flags": ["too_short", "abbreviation_or_nonstandard"],
            "is_core_clean": False,
        }
        clean_candidate = {
            **non_core_candidate,
            "pair_id": "cap__cab",
            "word_a": "cap",
            "word_b": "cab",
            "phonemes_a": ["K", "AE1", "P"],
            "phonemes_b": ["K", "AE1", "B"],
            "phoneme_contrast": "P/B",
            "contrast_position": "final",
            "filter_status": "candidate",
            "quality_label": "core_clean",
            "quality_flags": [],
            "is_core_clean": True,
        }

        self.assertEqual(valid_candidates([clean_candidate, non_core_candidate]), [clean_candidate])
        self.assertEqual(
            valid_candidates([clean_candidate, non_core_candidate], include_non_core=True),
            [clean_candidate, non_core_candidate],
        )

    def test_dry_run_writes_no_file(self) -> None:
        from scripts.build_minimal_pair_sft_manifest import main

        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "sft.jsonl"
            stdout = io.StringIO()
            with mock.patch(
                "sys.argv",
                [
                    "build_minimal_pair_sft_manifest.py",
                    "--candidates-path",
                    str(CANDIDATES_FIXTURE),
                    "--output-path",
                    str(output),
                    "--num-examples",
                    "40",
                    "--dry-run",
                ],
            ), redirect_stdout(stdout):
                main()

            summary = json.loads(stdout.getvalue())

        self.assertFalse(output.exists())
        self.assertEqual(summary["status"], "sft_manifest_only_no_audio_generated")
        self.assertEqual(summary["total_rows"], 40)

    def test_cli_writes_jsonl(self) -> None:
        from scripts.build_minimal_pair_sft_manifest import main

        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "sft.jsonl"
            with mock.patch(
                "sys.argv",
                [
                    "build_minimal_pair_sft_manifest.py",
                    "--candidates-path",
                    str(CANDIDATES_FIXTURE),
                    "--output-path",
                    str(output),
                    "--num-examples",
                    "40",
                    "--seed",
                    "13",
                ],
            ):
                main()

            rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

        self.assertEqual(len(rows), 40)


if __name__ == "__main__":
    unittest.main()
