from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from scripts.generate_cmudict_minimal_pair_candidates import (
    contrast_position_for,
    generate_candidates,
    normalize_phonemes_for_compare,
    normalize_word,
    one_phoneme_difference,
    phoneme_difference_count,
)


FIXTURES = Path(__file__).parent / "fixtures"
CMUDICT_FIXTURE = FIXTURES / "cmudict_tiny.dict"
COMMON_WORDS_FIXTURE = FIXTURES / "common_words_tiny.txt"


class CmudictCandidateGeneratorTests(unittest.TestCase):
    def test_normalization_helpers(self) -> None:
        self.assertEqual(normalize_word("TREE(1)"), "tree")
        self.assertEqual(normalize_phonemes_for_compare(["IY1", "T"]), ("IY", "T"))

    def test_one_phoneme_difference_uses_stress_stripped_comparison(self) -> None:
        self.assertEqual(
            one_phoneme_difference(("T", "R", "IY1"), ("TH", "R", "IY1")),
            (0, "T", "TH"),
        )
        self.assertEqual(phoneme_difference_count(("P", "EH1", "R"), ("P", "EH1", "R")), 0)
        self.assertIsNone(one_phoneme_difference(("T", "R"), ("T", "R", "IY1")))
        self.assertIsNone(one_phoneme_difference(("T", "R"), ("P", "L")))

    def test_contrast_position(self) -> None:
        self.assertEqual(contrast_position_for(0, 3), "initial")
        self.assertEqual(contrast_position_for(1, 3), "medial")
        self.assertEqual(contrast_position_for(2, 3), "final")

    def test_generate_candidates_filters_words_and_preserves_output_phonemes(self) -> None:
        candidates, summary = generate_candidates(
            cmudict_path=CMUDICT_FIXTURE,
            common_words_path=COMMON_WORDS_FIXTURE,
        )

        pair_ids = {candidate["pair_id"] for candidate in candidates}
        self.assertIn("three__tree", pair_ids)
        self.assertIn("sheep__ship", pair_ids)
        self.assertIn("cab__cap", pair_ids)
        self.assertNotIn("pair__pear", pair_ids)
        self.assertEqual(summary["num_candidates"], 3)

        tree_three = next(candidate for candidate in candidates if candidate["pair_id"] == "three__tree")
        self.assertEqual(
            set(tree_three),
            {
                "pair_id",
                "word_a",
                "word_b",
                "phonemes_a",
                "phonemes_b",
                "phoneme_contrast",
                "contrast_type",
                "contrast_position",
                "num_phoneme_differences",
                "source",
                "is_homophone",
                "is_accent_dependent",
                "filter_status",
                "quality_label",
                "quality_flags",
                "is_core_clean",
                "notes",
            },
        )
        self.assertEqual(tree_three["phonemes_a"], ["TH", "R", "IY1"])
        self.assertEqual(tree_three["phonemes_b"], ["T", "R", "IY1"])
        self.assertEqual(tree_three["phoneme_contrast"], "TH/T")
        self.assertEqual(tree_three["contrast_type"], "consonant")
        self.assertEqual(tree_three["contrast_position"], "initial")
        self.assertEqual(tree_three["num_phoneme_differences"], 1)
        self.assertEqual(tree_three["filter_status"], "candidate")
        self.assertEqual(tree_three["quality_label"], "core_clean")
        self.assertEqual(tree_three["quality_flags"], [])
        self.assertTrue(tree_three["is_core_clean"])
        self.assertIn("audio_validation_not_run", tree_three["notes"])

    def test_include_homophones_keeps_zero_difference_homophone_pairs(self) -> None:
        candidates, _summary = generate_candidates(
            cmudict_path=CMUDICT_FIXTURE,
            common_words_path=COMMON_WORDS_FIXTURE,
            include_homophones=True,
        )

        homophone = next(candidate for candidate in candidates if candidate["pair_id"] == "pair__pear")
        self.assertTrue(homophone["is_homophone"])
        self.assertEqual(homophone["contrast_type"], "homophone")
        self.assertEqual(homophone["contrast_position"], "unknown")
        self.assertEqual(homophone["num_phoneme_differences"], 0)
        self.assertEqual(homophone["filter_status"], "homophone")
        self.assertEqual(homophone["quality_label"], "homophone_spelling")
        self.assertIn("homophone_spelling", homophone["quality_flags"])
        self.assertFalse(homophone["is_core_clean"])
        self.assertIn("homophone_spelling_candidate", homophone["notes"])

    def test_default_quality_filter_excludes_too_short_nonstandard_and_sensitive_pairs(self) -> None:
        candidates, summary = generate_candidates(
            cmudict_path=CMUDICT_FIXTURE,
            common_words_path=COMMON_WORDS_FIXTURE,
        )

        pair_ids = {candidate["pair_id"] for candidate in candidates}
        self.assertNotIn("al__el", pair_ids)
        self.assertNotIn("aim__im", pair_ids)
        self.assertNotIn("ann__en", pair_ids)
        self.assertGreater(summary["num_skipped_non_core_candidates"], 0)

    def test_include_non_core_keeps_quality_labeled_candidates(self) -> None:
        candidates, _summary = generate_candidates(
            cmudict_path=CMUDICT_FIXTURE,
            common_words_path=COMMON_WORDS_FIXTURE,
            include_non_core=True,
            min_word_length=2,
        )

        al_el = next(candidate for candidate in candidates if candidate["pair_id"] == "al__el")
        self.assertFalse(al_el["is_core_clean"])
        self.assertIn("abbreviation_or_nonstandard", al_el["quality_flags"])
        self.assertIn(al_el["quality_label"], {"proper_name", "abbreviation_or_nonstandard"})

    def test_allowlist_overrides_default_word_quality_filters(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            allowlist_path = Path(tmpdir) / "allow.txt"
            allowlist_path.write_text("al\nel\n", encoding="utf-8")
            candidates, _summary = generate_candidates(
                cmudict_path=CMUDICT_FIXTURE,
                common_words_path=COMMON_WORDS_FIXTURE,
                allowlist_path=allowlist_path,
                min_word_length=2,
            )

        pair_ids = {candidate["pair_id"] for candidate in candidates}
        self.assertIn("al__el", pair_ids)

    def test_max_pairs_limits_output(self) -> None:
        candidates, summary = generate_candidates(
            cmudict_path=CMUDICT_FIXTURE,
            common_words_path=COMMON_WORDS_FIXTURE,
            max_pairs=2,
        )

        self.assertEqual(len(candidates), 2)
        self.assertEqual(summary["max_pairs"], 2)

    def test_cli_writes_jsonl(self) -> None:
        from scripts.generate_cmudict_minimal_pair_candidates import main

        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "candidates.jsonl"
            with mock.patch(
                "sys.argv",
                [
                    "generate_cmudict_minimal_pair_candidates.py",
                    "--cmudict-path",
                    str(CMUDICT_FIXTURE),
                    "--common-words-path",
                    str(COMMON_WORDS_FIXTURE),
                    "--output-path",
                    str(output),
                    "--max-pairs",
                    "1",
                ],
            ):
                main()

            rows = [
                json.loads(line)
                for line in output.read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual(len(rows), 1)

    def test_dry_run_prints_summary_without_writing_output(self) -> None:
        from scripts.generate_cmudict_minimal_pair_candidates import main

        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "candidates.jsonl"
            stdout = io.StringIO()
            with mock.patch(
                "sys.argv",
                [
                    "generate_cmudict_minimal_pair_candidates.py",
                    "--cmudict-path",
                    str(CMUDICT_FIXTURE),
                    "--common-words-path",
                    str(COMMON_WORDS_FIXTURE),
                    "--output-path",
                    str(output),
                    "--dry-run",
                ],
            ), redirect_stdout(stdout):
                main()

            summary = json.loads(stdout.getvalue())

        self.assertFalse(output.exists())
        self.assertEqual(summary["status"], "candidate_generation_only_no_audio_generated")


if __name__ == "__main__":
    unittest.main()
