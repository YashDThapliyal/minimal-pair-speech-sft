from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from scripts.evaluate_qwen_sft_checkpoint import (
    build_parser,
    load_peft_adapter_on_component,
    run_evaluation,
)
from scripts.format_qwen_sft_dataset import build_messages
from scripts.evaluate_minimal_pair_outputs import score_predictions


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def eval_row(item_id: str, audio_path: Path) -> dict:
    target_transcript = "The word is tree."
    return {
        "id": item_id,
        "split": "dev",
        "audio_path": str(audio_path),
        "target_transcript": target_transcript,
        "target_word": "tree",
        "confusable_word": "three",
        "pair_id": "tree__three",
        "context_type": "neutral",
        "context_subtype": "neutral",
        "prompt_name": "exact_v1",
        "messages": build_messages(str(audio_path), target_transcript),
    }


class QwenSftCheckpointEvaluatorTests(unittest.TestCase):
    def test_parser_accepts_checkpoint_dir(self) -> None:
        args = build_parser().parse_args(
            [
                "--eval-path",
                "dev.jsonl",
                "--checkpoint-dir",
                "checkpoint",
            ]
        )

        self.assertEqual(args.checkpoint_dir, Path("checkpoint"))
        self.assertEqual(args.train_component, "thinker")

    def test_dry_run_writes_evaluator_compatible_predictions(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            wav = tmp / "audio.wav"
            wav.write_bytes(b"RIFFfakewav")
            eval_path = tmp / "dev.jsonl"
            output_path = tmp / "predictions.jsonl"
            metadata = [eval_row("sft_dev_0001", wav)]
            write_jsonl(eval_path, metadata)

            predictions = run_evaluation(
                eval_path=eval_path,
                model_name="Qwen/Qwen2.5-Omni-3B",
                output_path=output_path,
                limit=1,
                dry_run=True,
                device_map="auto",
                torch_dtype="auto",
                disable_talker=True,
                max_new_tokens=64,
                checkpoint_dir=None,
                train_component="thinker",
            )

            self.assertTrue(output_path.exists())
            self.assertEqual(len(predictions), 1)
            self.assertEqual(predictions[0]["error"], "dry_run")
            self.assertIn("model_output", predictions[0])

            scored, summary = score_predictions(metadata, predictions)
            self.assertEqual(len(scored), 1)
            self.assertEqual(summary["total_examples"], 1)

    def test_missing_audio_fails_in_dry_run_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            eval_path = tmp / "dev.jsonl"
            write_jsonl(eval_path, [eval_row("sft_dev_0001", tmp / "missing.wav")])

            with self.assertRaisesRegex(FileNotFoundError, "missing audio"):
                run_evaluation(
                    eval_path=eval_path,
                    model_name="Qwen/Qwen2.5-Omni-3B",
                    output_path=tmp / "predictions.jsonl",
                    limit=1,
                    dry_run=True,
                    device_map="auto",
                torch_dtype="auto",
                disable_talker=True,
                max_new_tokens=64,
                checkpoint_dir=None,
                train_component="thinker",
            )

    def test_checkpoint_adapter_loads_onto_thinker_not_top_level(self) -> None:
        class Thinker:
            def forward(self, input_ids=None, labels=None):
                return None

        class Model:
            def __init__(self) -> None:
                self.thinker = Thinker()

            def forward(self):  # pragma: no cover - should not be adapted.
                return None

        model = Model()
        calls = []

        class FakePeftModel:
            @staticmethod
            def from_pretrained(component, checkpoint_dir):
                calls.append((component, checkpoint_dir))
                return {"adapted": component}

        fake_peft = SimpleNamespace(PeftModel=FakePeftModel)
        with mock.patch.dict(sys.modules, {"peft": fake_peft}):
            adapted = load_peft_adapter_on_component(
                model=model,
                checkpoint_dir=Path("checkpoint"),
                train_component="thinker",
            )

        self.assertEqual(adapted, {"adapted": calls[0][0]})
        self.assertEqual(model.thinker, adapted)
        self.assertEqual(calls[0][1], Path("checkpoint"))

    def test_base_mode_does_not_require_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            wav = tmp / "audio.wav"
            wav.write_bytes(b"RIFFfakewav")
            eval_path = tmp / "dev.jsonl"
            output_path = tmp / "predictions.jsonl"
            write_jsonl(eval_path, [eval_row("sft_dev_0001", wav)])

            predictions = run_evaluation(
                eval_path=eval_path,
                model_name="Qwen/Qwen2.5-Omni-3B",
                output_path=output_path,
                limit=1,
                dry_run=True,
                device_map="auto",
                torch_dtype="auto",
                disable_talker=True,
                max_new_tokens=64,
                checkpoint_dir=None,
                train_component="thinker",
            )

            self.assertEqual(len(predictions), 1)


if __name__ == "__main__":
    unittest.main()
