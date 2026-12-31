from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from synthetic_phoneme_pipeline.io import (
    make_uttid,
    prepare_output_dir,
    read_text_lines,
    write_json,
    write_jsonl,
)
from synthetic_phoneme_pipeline.reports import write_report


class PipelineHelperTests(unittest.TestCase):
    def test_read_text_lines_skips_blank_lines_and_preserves_line_numbers(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = Path(tmpdir) / "input.txt"
            input_path.write_text(
                "\nFirst sentence.\n   \nSecond sentence.\n",
                encoding="utf-8",
            )

            self.assertEqual(
                read_text_lines(input_path),
                [(2, "First sentence."), (4, "Second sentence.")],
            )

    def test_make_uttid_is_stable_and_zero_padded(self) -> None:
        self.assertEqual(make_uttid(0), "sample_000000")
        self.assertEqual(make_uttid(42), "sample_000042")

    def test_write_jsonl_round_trips_records(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "metadata.jsonl"
            records = [
                {"uttid": "sample_000000", "text": "hello"},
                {"uttid": "sample_000001", "text": "world"},
            ]
            write_jsonl(output_path, records)

            parsed = [
                json.loads(line)
                for line in output_path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(parsed, records)

    def test_prepare_output_dir_requires_overwrite_for_non_empty_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir) / "run"
            output_dir.mkdir()
            (output_dir / "metadata.jsonl").write_text("{}", encoding="utf-8")

            with self.assertRaises(FileExistsError):
                prepare_output_dir(output_dir, overwrite=False)

            prepare_output_dir(output_dir, overwrite=True)
            self.assertTrue((output_dir / "audio").is_dir())
            self.assertFalse((output_dir / "metadata.jsonl").exists())

    def test_run_config_and_report_files_are_created(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            write_json(tmp / "run_config.json", {"sample_rate": 16000})
            write_report(
                tmp / "report.md",
                run_started_at=__import__("datetime").datetime.now().astimezone(),
                input_path=Path("input.txt"),
                output_dir=tmp,
                model_path=Path("model.onnx"),
                config_path=Path("model.onnx.json"),
                records=[
                    {
                        "uttid": "sample_000000",
                        "input_line_number": 1,
                        "text": "hello",
                        "audio_path": "audio/sample_000000.wav",
                        "duration_sec": 1.0,
                    }
                ],
                failures=[],
                phonemizer_command="espeak-ng -q --ipa=3 -v en-us",
            )

            self.assertTrue((tmp / "run_config.json").exists())
            self.assertIn(
                "metadata.jsonl",
                (tmp / "report.md").read_text(encoding="utf-8"),
            )


if __name__ == "__main__":
    unittest.main()
