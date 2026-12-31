from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.evaluate_minimal_pair_outputs import score_predictions
from scripts.run_openai_minimal_pair_baseline import default_output_path, run_openai_baseline
from scripts.run_qwen_minimal_pair_baseline import run_qwen_baseline


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def metadata_rows() -> list[dict]:
    return [
        {
            "id": "mp_0001",
            "audio_path": "audio/mp_0001.wav",
            "text": "I got tree apples.",
            "target_transcript": "I got tree apples.",
            "target_word": "tree",
            "confusable_word": "three",
            "context_type": "misleading",
            "contrast_type": "initial_consonant",
            "prompt": "Transcribe the audio exactly as spoken.",
        },
        {
            "id": "mp_0002",
            "audio_path": "audio/mp_0002.wav",
            "text": "I got three apples.",
            "target_transcript": "I got three apples.",
            "target_word": "three",
            "confusable_word": "tree",
            "context_type": "supportive",
            "contrast_type": "initial_consonant",
            "prompt": "Transcribe the audio exactly as spoken.",
        },
    ]


def make_metadata_file(tmp: Path) -> Path:
    metadata_path = tmp / "metadata.jsonl"
    write_jsonl(metadata_path, metadata_rows())
    audio_dir = tmp / "audio"
    audio_dir.mkdir()
    (audio_dir / "mp_0001.wav").write_bytes(b"wav-1")
    (audio_dir / "mp_0002.wav").write_bytes(b"wav-2")
    return metadata_path


class OpenAIBaselineRunnerTests(unittest.TestCase):
    def test_openai_default_output_paths_match_requested_names(self) -> None:
        self.assertEqual(
            str(default_output_path("gpt-4o-transcribe")),
            "outputs/minimal_pairs_10/openai_gpt4o_transcribe_predictions.jsonl",
        )
        self.assertEqual(
            str(default_output_path("gpt-4o-mini-transcribe")),
            "outputs/minimal_pairs_10/openai_gpt4o_mini_transcribe_predictions.jsonl",
        )

    def test_openai_runner_writes_limited_schema_and_evaluator_compatible_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            metadata_path = make_metadata_file(tmp)
            output_path = tmp / "openai_predictions.jsonl"

            rows = run_openai_baseline(
                metadata_path=metadata_path,
                output_path=output_path,
                model="gpt-4o-transcribe",
                limit=1,
                dry_run=False,
                transcribe_fn=lambda audio_path, model, prompt: "I got tree apples.",
            )

            self.assertEqual(len(rows), 1)
            written = read_jsonl(output_path)
            self.assertEqual(written[0]["id"], "mp_0001")
            self.assertEqual(written[0]["model"], "gpt-4o-transcribe")
            self.assertEqual(written[0]["prompt_name"], "exact_v1")
            self.assertEqual(written[0]["prediction"], "I got tree apples.")
            self.assertEqual(written[0]["model_output"], "I got tree apples.")
            self.assertIn("transcription_prompt", written[0])

            scored, summary = score_predictions(metadata_rows()[:1], written)
            self.assertTrue(scored[0]["preserved_target"])
            self.assertEqual(summary["preserved_target_count"], 1)

    def test_openai_dry_run_writes_error_rows_without_api_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            metadata_path = make_metadata_file(tmp)
            output_path = tmp / "dry_run.jsonl"

            rows = run_openai_baseline(
                metadata_path=metadata_path,
                output_path=output_path,
                model="gpt-4o-transcribe",
                limit=1,
                dry_run=True,
            )

            self.assertEqual(rows[0]["error"], "dry_run")
            self.assertEqual(rows[0]["prediction"], "")

    def test_openai_runner_writes_error_row_when_transcription_fails(self) -> None:
        def fail_transcribe(audio_path: Path, model: str, prompt: str) -> str:
            raise RuntimeError("api failed")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            metadata_path = make_metadata_file(tmp)
            output_path = tmp / "openai_errors.jsonl"

            rows = run_openai_baseline(
                metadata_path=metadata_path,
                output_path=output_path,
                model="gpt-4o-transcribe",
                limit=1,
                dry_run=False,
                transcribe_fn=fail_transcribe,
            )

            self.assertEqual(rows[0]["prediction"], "")
            self.assertIn("api failed", rows[0]["error"])


class FakeQwenRunner:
    def __init__(self, *, should_fail: bool = False) -> None:
        self.should_fail = should_fail

    def transcribe(self, audio_path: Path, max_new_tokens: int) -> str:
        if self.should_fail:
            raise RuntimeError("qwen failed")
        return "I got tree apples."


class QwenBaselineRunnerTests(unittest.TestCase):
    def test_qwen_runner_writes_limited_schema_and_evaluator_compatible_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            metadata_path = make_metadata_file(tmp)
            output_path = tmp / "qwen_predictions.jsonl"

            rows = run_qwen_baseline(
                metadata_path=metadata_path,
                output_path=output_path,
                model_id="Qwen/Qwen2.5-Omni-3B",
                limit=1,
                device_map="auto",
                torch_dtype="auto",
                disable_talker=True,
                max_new_tokens=64,
                dry_run=False,
                runner_factory=lambda: FakeQwenRunner(),
            )

            self.assertEqual(len(rows), 1)
            written = read_jsonl(output_path)
            self.assertEqual(written[0]["id"], "mp_0001")
            self.assertEqual(written[0]["model"], "Qwen/Qwen2.5-Omni-3B")
            self.assertEqual(written[0]["prompt_name"], "exact_v1")
            self.assertEqual(written[0]["prediction"], "I got tree apples.")
            self.assertEqual(written[0]["model_output"], "I got tree apples.")
            self.assertIn("system_prompt", written[0])
            self.assertIn("user_prompt", written[0])

            scored, summary = score_predictions(metadata_rows()[:1], written)
            self.assertTrue(scored[0]["preserved_target"])
            self.assertEqual(summary["preserved_target_count"], 1)

    def test_qwen_dry_run_writes_error_rows_without_loading_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            metadata_path = make_metadata_file(tmp)
            output_path = tmp / "qwen_dry_run.jsonl"

            rows = run_qwen_baseline(
                metadata_path=metadata_path,
                output_path=output_path,
                model_id="Qwen/Qwen2.5-Omni-3B",
                limit=1,
                device_map="auto",
                torch_dtype="auto",
                disable_talker=True,
                max_new_tokens=64,
                dry_run=True,
                runner_factory=lambda: (_ for _ in ()).throw(RuntimeError("loaded")),
            )

            self.assertEqual(rows[0]["error"], "dry_run")
            self.assertEqual(rows[0]["prediction"], "")

    def test_qwen_runner_writes_error_row_when_inference_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            metadata_path = make_metadata_file(tmp)
            output_path = tmp / "qwen_errors.jsonl"

            rows = run_qwen_baseline(
                metadata_path=metadata_path,
                output_path=output_path,
                model_id="Qwen/Qwen2.5-Omni-3B",
                limit=1,
                device_map="auto",
                torch_dtype="auto",
                disable_talker=True,
                max_new_tokens=64,
                dry_run=False,
                runner_factory=lambda: FakeQwenRunner(should_fail=True),
            )

            self.assertEqual(rows[0]["prediction"], "")
            self.assertIn("qwen failed", rows[0]["error"])


if __name__ == "__main__":
    unittest.main()
