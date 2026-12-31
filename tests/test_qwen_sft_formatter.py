from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.format_qwen_sft_dataset import (
    format_qwen_sft_dataset,
    prompt_leaks_answer,
    read_jsonl,
)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def metadata_row(
    item_id: str,
    split: str,
    audio_name: str,
    target_word: str = "tree",
    confusable_word: str = "three",
) -> dict:
    return {
        "id": item_id,
        "split": split,
        "audio_path": f"audio/{audio_name}",
        "target_transcript": f"The word is {target_word}.",
        "target_word": target_word,
        "confusable_word": confusable_word,
        "pair_id": f"{target_word}__{confusable_word}",
        "context_type": "neutral",
        "context_subtype": "neutral",
        "prompt_name": "exact_v1",
        "sentence": f"The word is {target_word}.",
        "contrast_type": "consonant",
        "contrast_position": "initial",
    }


class QwenSftFormatterTests(unittest.TestCase):
    def make_metadata_fixture(self, tmp: Path) -> Path:
        source_dir = tmp / "source"
        audio_dir = source_dir / "audio"
        audio_dir.mkdir(parents=True)
        for audio_name in ("train.wav", "dev.wav", "test.wav"):
            (audio_dir / audio_name).write_bytes(b"RIFFfakewav")

        metadata_path = source_dir / "metadata.jsonl"
        write_jsonl(
            metadata_path,
            [
                metadata_row("sft_train_0001", "train", "train.wav", "tree", "three"),
                metadata_row("sft_dev_0001", "dev", "dev.wav", "ship", "sheep"),
                metadata_row("sft_test_0001", "test", "test.wav", "tin", "thin"),
            ],
        )
        return metadata_path

    def test_formatter_writes_split_files_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            metadata_path = self.make_metadata_fixture(tmp)
            output_dir = tmp / "qwen"

            summary = format_qwen_sft_dataset(
                metadata_path=metadata_path,
                output_dir=output_dir,
            )

            self.assertTrue((output_dir / "train.jsonl").exists())
            self.assertTrue((output_dir / "dev.jsonl").exists())
            self.assertTrue((output_dir / "test.jsonl").exists())
            self.assertTrue((output_dir / "dataset_summary.json").exists())
            self.assertEqual(summary["total_rows"], 3)
            self.assertEqual(
                summary["output_row_counts_by_split"],
                {"train": 1, "dev": 1, "test": 1},
            )
            self.assertEqual(summary["missing_audio_count"], 0)

    def test_messages_have_expected_roles_and_answer(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            metadata_path = self.make_metadata_fixture(tmp)
            output_dir = tmp / "qwen"

            format_qwen_sft_dataset(metadata_path=metadata_path, output_dir=output_dir)
            train_row = read_jsonl(output_dir / "train.jsonl")[0]

            self.assertEqual([m["role"] for m in train_row["messages"]], ["system", "user", "assistant"])
            self.assertEqual(train_row["messages"][2]["content"], train_row["target_transcript"])
            self.assertEqual(train_row["prompt_name"], "exact_v1")
            self.assertFalse(
                prompt_leaks_answer(
                    train_row["messages"],
                    train_row["target_word"],
                    train_row["confusable_word"],
                )
            )

    def test_audio_path_points_to_existing_wav_without_copying(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            metadata_path = self.make_metadata_fixture(tmp)
            output_dir = tmp / "qwen"

            format_qwen_sft_dataset(metadata_path=metadata_path, output_dir=output_dir)
            train_row = read_jsonl(output_dir / "train.jsonl")[0]

            audio_path = Path(train_row["audio_path"])
            if not audio_path.is_absolute():
                audio_path = Path.cwd() / audio_path
            self.assertTrue(audio_path.exists())
            self.assertEqual(audio_path.suffix, ".wav")

    def test_missing_audio_fails_when_requested(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            source_dir = tmp / "source"
            metadata_path = source_dir / "metadata.jsonl"
            write_jsonl(
                metadata_path,
                [metadata_row("sft_train_0001", "train", "missing.wav")],
            )

            with self.assertRaisesRegex(FileNotFoundError, "missing"):
                format_qwen_sft_dataset(
                    metadata_path=metadata_path,
                    output_dir=tmp / "qwen",
                    fail_on_missing_audio=True,
                )

    def test_missing_audio_can_be_summarized_without_failing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            source_dir = tmp / "source"
            metadata_path = source_dir / "metadata.jsonl"
            write_jsonl(
                metadata_path,
                [metadata_row("sft_train_0001", "train", "missing.wav")],
            )

            summary = format_qwen_sft_dataset(
                metadata_path=metadata_path,
                output_dir=tmp / "qwen",
                fail_on_missing_audio=False,
            )

            self.assertEqual(summary["missing_audio_count"], 1)
            self.assertTrue((tmp / "qwen/train.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
