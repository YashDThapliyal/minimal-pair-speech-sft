from __future__ import annotations

import io
import json
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from scripts.build_minimal_pair_benchmark_manifest import (
    REQUIRED_MANIFEST_FIELDS,
    build_manifest,
    target_context_counts,
)


FIXTURES = Path(__file__).parent / "fixtures"
CANDIDATES_FIXTURE = FIXTURES / "candidate_pairs_tiny.jsonl"


class MinimalPairManifestBuilderTests(unittest.TestCase):
    def test_target_context_counts_uses_requested_distribution(self) -> None:
        self.assertEqual(
            target_context_counts(100),
            {
                "neutral": 30,
                "supportive": 30,
                "misleading": 30,
                "word_isolated": 10,
            },
        )
        self.assertEqual(sum(target_context_counts(17).values()), 17)

    def test_build_manifest_creates_requested_rows_when_enough_combinations_exist(self) -> None:
        rows, summary = build_manifest(CANDIDATES_FIXTURE, num_examples=20, seed=13)

        self.assertEqual(len(rows), 20)
        self.assertEqual(summary["selected_num_examples"], 20)
        self.assertEqual(summary["warnings"], [])
        self.assertEqual(rows[0]["id"], "mp100_0001")
        self.assertEqual(rows[0]["audio_path"], "outputs/minimal_pairs_100/audio/mp100_0001.wav")

    def test_context_distribution_is_as_close_as_requested(self) -> None:
        rows, summary = build_manifest(CANDIDATES_FIXTURE, num_examples=20, seed=13)

        expected_counts = summary["requested_context_counts"]
        actual_counts = Counter(row["context_type"] for row in rows)
        self.assertEqual(dict(actual_counts), expected_counts)

    def test_manifest_includes_both_pair_directions(self) -> None:
        rows, _summary = build_manifest(CANDIDATES_FIXTURE, num_examples=32, seed=5)
        directions = {
            (row["target_word"], row["confusable_word"])
            for row in rows
            if {row["target_word"], row["confusable_word"]} == {"tree", "three"}
        }

        self.assertIn(("tree", "three"), directions)
        self.assertIn(("three", "tree"), directions)

    def test_required_metadata_fields_and_defaults_are_present(self) -> None:
        rows, _summary = build_manifest(CANDIDATES_FIXTURE, num_examples=4, seed=13)
        row = rows[0]

        self.assertEqual(set(row), REQUIRED_MANIFEST_FIELDS)
        self.assertEqual(row["split"], "test")
        self.assertEqual(row["prompt_name"], "exact_v1")
        self.assertEqual(row["tts_backend"], "piper")
        self.assertEqual(row["voice_id"], "en_US-amy-low")
        self.assertEqual(row["generator_version"], "phase3c_manifest_v1")
        self.assertEqual(row["dataset_version"], "minimal_pairs_phase3_100_v1")
        self.assertEqual(row["target_transcript"], row["sentence"])

    def test_manifest_avoids_duplicate_rows(self) -> None:
        rows, _summary = build_manifest(CANDIDATES_FIXTURE, num_examples=20, seed=13)
        duplicate_keys = [
            (
                row["target_word"],
                row["confusable_word"],
                row["sentence"],
                row["context_type"],
            )
            for row in rows
        ]

        self.assertEqual(len(duplicate_keys), len(set(duplicate_keys)))

    def test_seed_is_deterministic(self) -> None:
        rows_a, _summary_a = build_manifest(CANDIDATES_FIXTURE, num_examples=20, seed=13)
        rows_b, _summary_b = build_manifest(CANDIDATES_FIXTURE, num_examples=20, seed=13)
        rows_c, _summary_c = build_manifest(CANDIDATES_FIXTURE, num_examples=20, seed=14)

        self.assertEqual(rows_a, rows_b)
        self.assertNotEqual(rows_a, rows_c)

    def test_dry_run_prints_summary_without_writing_output(self) -> None:
        from scripts.build_minimal_pair_benchmark_manifest import main

        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "minimal_pairs_100.jsonl"
            stdout = io.StringIO()
            with mock.patch(
                "sys.argv",
                [
                    "build_minimal_pair_benchmark_manifest.py",
                    "--candidates-path",
                    str(CANDIDATES_FIXTURE),
                    "--output-path",
                    str(output),
                    "--num-examples",
                    "20",
                    "--dry-run",
                ],
            ), redirect_stdout(stdout):
                main()

            summary = json.loads(stdout.getvalue())

        self.assertFalse(output.exists())
        self.assertEqual(summary["status"], "manifest_only_no_audio_generated")
        self.assertEqual(summary["selected_num_examples"], 20)

    def test_cli_writes_jsonl_manifest(self) -> None:
        from scripts.build_minimal_pair_benchmark_manifest import main

        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "minimal_pairs_100.jsonl"
            with mock.patch(
                "sys.argv",
                [
                    "build_minimal_pair_benchmark_manifest.py",
                    "--candidates-path",
                    str(CANDIDATES_FIXTURE),
                    "--output-path",
                    str(output),
                    "--num-examples",
                    "8",
                    "--seed",
                    "13",
                ],
            ):
                main()

            rows = [
                json.loads(line)
                for line in output.read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual(len(rows), 8)
        self.assertTrue(all(row["audio_path"].startswith("outputs/minimal_pairs_100/audio/") for row in rows))


if __name__ == "__main__":
    unittest.main()
