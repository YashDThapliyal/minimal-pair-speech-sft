from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.summarize_minimal_pair_results import markdown_table, summary_table_rows


class ResultsSummaryTests(unittest.TestCase):
    def test_summary_table_generation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            primary = tmp / "openai_gpt4o_transcribe_summary.json"
            mini = tmp / "openai_gpt4o_mini_transcribe_summary.json"
            primary.write_text(
                json.dumps(
                    {
                        "model": "gpt-4o-transcribe",
                        "total_examples": 10,
                        "minimal_pair_preservation_accuracy": 1.0,
                        "autocorrection_rate": 0.0,
                        "ambiguous_or_extra_count": 0,
                        "average_wer": 0.0,
                        "autocorrected_examples": [],
                    }
                ),
                encoding="utf-8",
            )
            mini.write_text(
                json.dumps(
                    {
                        "model": "gpt-4o-mini-transcribe",
                        "total_examples": 10,
                        "minimal_pair_preservation_accuracy": 0.6,
                        "autocorrection_rate": 0.1,
                        "ambiguous_or_extra_count": 0,
                        "average_wer": 0.0867,
                        "autocorrected_examples": [
                            {
                                "id": "mp_0001",
                                "target_word": "tree",
                                "confusable_word": "three",
                                "model_output": "I got three apples.",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            table = markdown_table(summary_table_rows([primary, mini]))

        self.assertIn("| gpt-4o-transcribe | 10 | 100.0% | 0.0% | 0 | 0.0000 | No autocorrections |", table)
        self.assertIn(
            "| gpt-4o-mini-transcribe | 10 | 60.0% | 10.0% | 0 | 0.0867 | Autocorrected tree -> three |",
            table,
        )


if __name__ == "__main__":
    unittest.main()
