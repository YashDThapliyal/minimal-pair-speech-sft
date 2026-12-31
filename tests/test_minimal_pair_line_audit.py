from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.audit_minimal_pair_manifest_lines import audit_manifest, render_markdown


def manifest_row(
    item_id: str,
    *,
    split: str,
    pair_id: str,
    target_word: str,
    confusable_word: str,
    context_type: str,
    sentence: str,
) -> dict:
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
        "context_subtype": "generic_instructional" if context_type == "misleading" else context_type,
        "template_id": "misleading_generic_context",
        "target_transcript": sentence,
        "audio_path": f"outputs/test/audio/{item_id}.wav",
        "prompt_name": "exact_v1",
        "tts_backend": "piper",
        "voice_id": "en_US-amy-low",
        "generator_version": "test",
        "dataset_version": "test",
        "source": "test",
        "is_homophone": False,
        "is_accent_dependent": False,
        "notes": "test",
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class MinimalPairLineAuditTests(unittest.TestCase):
    def test_audit_reports_generic_instructional_and_flags_quality_repetition_reasons(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "manifest.jsonl"
            rows = [
                manifest_row(
                    f"row_{index}",
                    split="train",
                    pair_id="ali__alley",
                    target_word="ali",
                    confusable_word="alley",
                    context_type="misleading",
                    sentence=f"The answer is ali, although another word may seem more likely {index}.",
                )
                for index in range(13)
            ]
            for row in rows:
                row["notes"] = "audio_validation_not_run; generic_misleading_template"
            write_jsonl(path, rows)

            audit = audit_manifest(path)
            markdown = render_markdown(audit)

        self.assertEqual(audit["rows_inspected"], 13)
        self.assertEqual(audit["flagged_row_count"], 13)
        self.assertEqual(audit["generic_instructional_misleading_count"], 13)
        self.assertEqual(audit["semantic_misleading_count"], 0)
        self.assertIn("proper_name", audit["reason_counts"])
        self.assertNotIn("generic_misleading_template", audit["reason_counts"])
        self.assertIn("repeated_pair_id", audit["reason_counts"])
        self.assertIn("exclude_from_default_core_manifest", audit["flagged_rows"][0]["recommended_action"])
        self.assertIn("Generic instructional misleading rows", markdown)
        self.assertIn("ali__alley", markdown)


if __name__ == "__main__":
    unittest.main()
