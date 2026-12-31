from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from synthetic_phoneme_pipeline.quality_filters import (
    classify_pair,
    classify_word,
    is_core_clean,
    quality_label_for_flags,
)


class QualityFilterTests(unittest.TestCase):
    def test_too_short_token_filtering(self) -> None:
        flags = classify_word("al")

        self.assertIn("too_short", flags)
        self.assertFalse(is_core_clean(flags))

    def test_abbreviation_nonstandard_token_filtering(self) -> None:
        flags = classify_word("im", min_word_length=2)

        self.assertIn("abbreviation_or_nonstandard", flags)
        self.assertEqual(quality_label_for_flags(flags), "abbreviation_or_nonstandard")

    def test_proper_name_filtering(self) -> None:
        flags = classify_word("annie")

        self.assertIn("proper_name", flags)
        self.assertIn("proper_name", classify_word("ali"))
        self.assertIn("proper_name", classify_word("bailey"))
        self.assertIn("proper_name", classify_word("rand"))

    def test_sensitive_adult_blocklist_filtering(self) -> None:
        flags = classify_word("anal")

        self.assertIn("sensitive_or_adult", flags)
        self.assertEqual(quality_label_for_flags(flags), "sensitive_or_adult")
        self.assertIn("sensitive_or_adult", classify_word("ass"))

    def test_allowlist_overrides_word_level_filters(self) -> None:
        flags = classify_word("anal", allowlist_words={"anal"})

        self.assertEqual(flags, [])

    def test_custom_blocklist_marks_needs_review(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "block.txt"
            path.write_text("garden\n", encoding="utf-8")
            blocklist_words = {"garden"}

        flags = classify_word("garden", blocklist_words=blocklist_words)
        self.assertIn("needs_review", flags)

    def test_pair_flags_include_homophone_accent_and_borderline(self) -> None:
        self.assertIn("homophone_spelling", classify_pair("pear", "pair", is_homophone=True))
        self.assertIn("accent_dependent", classify_pair("cot", "caught", is_accent_dependent=True))
        self.assertIn("borderline_acoustic", classify_pair("actor", "after"))


if __name__ == "__main__":
    unittest.main()
