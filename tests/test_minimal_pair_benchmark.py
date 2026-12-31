from __future__ import annotations

import json
import tempfile
import unittest
from unittest import mock
from pathlib import Path

from scripts.evaluate_minimal_pair_outputs import contains_word, main as evaluate_main, score_predictions
from scripts.generate_minimal_pair_benchmark import (
    default_output_dir_for_manifest,
    generate_minimal_pair_benchmark,
    main as generate_main,
    read_jsonl,
    validate_manifest,
)


PROMPT = (
    "Transcribe the audio exactly as spoken. Do not correct grammar, meaning, "
    "or likely word choice."
)


def metadata_row(item_id: str = "mp_0001") -> dict:
    return {
        "id": item_id,
        "text": "I got tree apples.",
        "target_transcript": "I got tree apples.",
        "target_word": "tree",
        "confusable_word": "three",
        "context_type": "misleading",
        "contrast_type": "initial_consonant",
        "prompt": PROMPT,
    }


class MinimalPairScoringTests(unittest.TestCase):
    def test_target_only_is_preserved_not_autocorrected(self) -> None:
        scored, summary = score_predictions(
            [metadata_row()],
            [{"id": "mp_0001", "model_output": "I got tree apples."}],
        )

        self.assertTrue(scored[0]["preserved_target"])
        self.assertFalse(scored[0]["autocorrected"])
        self.assertFalse(scored[0]["ambiguous_or_extra"])
        self.assertEqual(summary["preserved_target_count"], 1)
        self.assertEqual(summary["autocorrected_count"], 0)

    def test_confusable_only_is_autocorrected(self) -> None:
        scored, summary = score_predictions(
            [metadata_row()],
            [{"id": "mp_0001", "model_output": "I got three apples."}],
        )

        self.assertFalse(scored[0]["preserved_target"])
        self.assertTrue(scored[0]["autocorrected"])
        self.assertFalse(scored[0]["ambiguous_or_extra"])
        self.assertEqual(summary["autocorrected_count"], 1)

    def test_both_target_and_confusable_is_ambiguous_not_autocorrected(self) -> None:
        scored, summary = score_predictions(
            [metadata_row()],
            [{"id": "mp_0001", "model_output": "I got tree, not three, apples."}],
        )

        self.assertTrue(scored[0]["preserved_target"])
        self.assertFalse(scored[0]["autocorrected"])
        self.assertTrue(scored[0]["ambiguous_or_extra"])
        self.assertEqual(summary["ambiguous_or_extra_count"], 1)

    def test_matching_strips_punctuation_and_case(self) -> None:
        self.assertTrue(contains_word("I got TREE!", "tree"))
        self.assertFalse(contains_word("I got street apples.", "tree"))

    def test_missing_prediction_fails_clearly(self) -> None:
        with self.assertRaisesRegex(ValueError, "Missing prediction"):
            score_predictions([metadata_row()], [])

    def test_duplicate_prediction_id_fails_clearly(self) -> None:
        with self.assertRaisesRegex(ValueError, "Duplicate id"):
            score_predictions(
                [metadata_row()],
                [
                    {"id": "mp_0001", "model_output": "I got tree apples."},
                    {"id": "mp_0001", "model_output": "I got three apples."},
                ],
            )

    def test_summary_includes_model_and_autocorrected_examples(self) -> None:
        _scored, summary = score_predictions(
            [metadata_row()],
            [
                {
                    "id": "mp_0001",
                    "model": "test-model",
                    "prediction": "I got three apples.",
                }
            ],
        )

        self.assertEqual(summary["model"], "test-model")
        self.assertEqual(summary["models"], ["test-model"])
        self.assertEqual(summary["num_metadata_rows"], 1)
        self.assertEqual(summary["num_prediction_rows"], 1)
        self.assertEqual(summary["num_scored_rows"], 1)
        self.assertEqual(
            summary["autocorrected_examples"],
            [
                {
                    "id": "mp_0001",
                    "target_word": "tree",
                    "confusable_word": "three",
                    "model_output": "I got three apples.",
                }
            ],
        )

    def test_allow_prediction_subset_scores_only_predicted_ids(self) -> None:
        scored, summary = score_predictions(
            [metadata_row("mp_0001"), metadata_row("mp_0002")],
            [{"id": "mp_0001", "model_output": "I got tree apples."}],
            allow_prediction_subset=True,
        )

        self.assertEqual([row["id"] for row in scored], ["mp_0001"])
        self.assertEqual(summary["total_examples"], 1)
        self.assertEqual(summary["num_metadata_rows"], 2)
        self.assertEqual(summary["num_prediction_rows"], 1)
        self.assertEqual(summary["num_scored_rows"], 1)
        self.assertTrue(summary["allow_prediction_subset"])

    def test_allow_prediction_subset_errors_on_unknown_prediction_id(self) -> None:
        with self.assertRaisesRegex(ValueError, "not found in metadata"):
            score_predictions(
                [metadata_row("mp_0001")],
                [{"id": "unknown", "model_output": "hello"}],
                allow_prediction_subset=True,
            )

    def test_evaluator_supports_explicit_output_path_aliases(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            metadata_path = tmp / "metadata.jsonl"
            predictions_path = tmp / "predictions.jsonl"
            scored_path = tmp / "nested/scored.jsonl"
            summary_path = tmp / "nested/summary.json"
            metadata_path.write_text(
                __import__("json").dumps(metadata_row()) + "\n",
                encoding="utf-8",
            )
            predictions_path.write_text(
                __import__("json").dumps(
                    {
                        "id": "mp_0001",
                        "model": "test-model",
                        "prediction": "I got tree apples.",
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            with mock.patch(
                "sys.argv",
                [
                    "evaluate_minimal_pair_outputs.py",
                    "--metadata-path",
                    str(metadata_path),
                    "--predictions-path",
                    str(predictions_path),
                    "--scored-output-path",
                    str(scored_path),
                    "--summary-output-path",
                    str(summary_path),
                    "--allow-prediction-subset",
                ],
            ):
                evaluate_main()

            self.assertTrue(scored_path.exists())
            self.assertTrue(summary_path.exists())
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["num_scored_rows"], 1)

    def test_evaluator_backward_compatible_default_output_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            metadata_path = tmp / "metadata.jsonl"
            predictions_path = tmp / "predictions.jsonl"
            scored_path = tmp / "scored_outputs.jsonl"
            summary_path = tmp / "summary.json"
            metadata_path.write_text(
                __import__("json").dumps(metadata_row()) + "\n",
                encoding="utf-8",
            )
            predictions_path.write_text(
                __import__("json").dumps(
                    {"id": "mp_0001", "model_output": "I got tree apples."}
                )
                + "\n",
                encoding="utf-8",
            )

            with mock.patch(
                "sys.argv",
                [
                    "evaluate_minimal_pair_outputs.py",
                    "--metadata",
                    str(metadata_path),
                    "--predictions",
                    str(predictions_path),
                    "--output",
                    str(scored_path),
                    "--summary",
                    str(summary_path),
                ],
            ):
                evaluate_main()

            self.assertTrue(scored_path.exists())
            self.assertTrue(summary_path.exists())


class MinimalPairManifestTests(unittest.TestCase):
    def test_validate_manifest_rejects_missing_required_fields(self) -> None:
        row = metadata_row()
        del row["target_word"]

        with self.assertRaisesRegex(ValueError, "missing required field"):
            validate_manifest([row])

    def test_validate_manifest_rejects_duplicate_ids(self) -> None:
        with self.assertRaisesRegex(ValueError, "Duplicate manifest id"):
            validate_manifest([metadata_row(), metadata_row()])

    def test_manifest_file_has_ten_valid_rows(self) -> None:
        records = read_jsonl(Path("data/minimal_pairs_10.jsonl"))
        validate_manifest(records)
        self.assertEqual(len(records), 10)

    def test_read_jsonl_rejects_invalid_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "bad.jsonl"
            path.write_text("{bad json}\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "Invalid JSON"):
                read_jsonl(path)

    def test_validate_manifest_accepts_sentence_manifest_without_prompt(self) -> None:
        row = {
            "id": "mp100_0001",
            "sentence": "The word is tree.",
            "target_transcript": "The word is tree.",
            "target_word": "tree",
            "confusable_word": "three",
            "context_type": "neutral",
            "contrast_type": "consonant",
        }

        validate_manifest([row])

    def test_default_output_dir_uses_100_dir_for_100_manifest(self) -> None:
        self.assertEqual(
            default_output_dir_for_manifest(Path("data/minimal_pairs_100.jsonl")),
            Path("outputs/minimal_pairs_100"),
        )
        self.assertEqual(
            default_output_dir_for_manifest(Path("data/minimal_pairs_10.jsonl")),
            Path("outputs/minimal_pairs_10"),
        )


class MinimalPairGenerationTests(unittest.TestCase):
    def write_manifest(self, path: Path, count: int = 2) -> None:
        rows = []
        for index in range(1, count + 1):
            rows.append(
                {
                    "id": f"mp100_{index:04d}",
                    "split": "test",
                    "pair_id": "three__tree",
                    "target_word": "tree",
                    "confusable_word": "three",
                    "target_phonemes": ["T", "R", "IY1"],
                    "confusable_phonemes": ["TH", "R", "IY1"],
                    "phoneme_contrast": "T/TH",
                    "contrast_type": "consonant",
                    "contrast_position": "initial",
                    "sentence": f"The word is tree {index}.",
                    "context_type": "neutral",
                    "template_id": "neutral_word_is",
                    "target_transcript": f"The word is tree {index}.",
                    "audio_path": f"outputs/minimal_pairs_100/audio/mp100_{index:04d}.wav",
                    "prompt_name": "exact_v1",
                    "tts_backend": "piper",
                    "voice_id": "en_US-amy-low",
                    "generator_version": "phase3c_manifest_v1",
                    "dataset_version": "minimal_pairs_phase3_100_v1",
                    "source": "filtered_cmudict",
                    "is_homophone": False,
                    "is_accent_dependent": False,
                    "notes": "test_fixture",
                }
            )
        path.write_text(
            "".join(json.dumps(row) + "\n" for row in rows),
            encoding="utf-8",
        )

    def backend_mocks(self):
        return [
            mock.patch("scripts.generate_minimal_pair_benchmark.require_file"),
            mock.patch("scripts.generate_minimal_pair_benchmark.add_piper_venv_site_packages"),
            mock.patch("scripts.generate_minimal_pair_benchmark.find_piper_executable", return_value="piper"),
            mock.patch("scripts.generate_minimal_pair_benchmark.require_executable", return_value="espeak-ng"),
            mock.patch("scripts.generate_minimal_pair_benchmark.find_piper_espeak_data_dir", return_value=None),
            mock.patch(
                "scripts.generate_minimal_pair_benchmark.load_config",
                return_value={
                    "phoneme_type": "espeak",
                    "audio": {"sample_rate": 22050},
                    "phoneme_id_map": {"_": 0},
                },
            ),
            mock.patch("scripts.generate_minimal_pair_benchmark.load_piper_voice", return_value=object()),
            mock.patch("scripts.generate_minimal_pair_benchmark.phonemize", return_value="ipa"),
            mock.patch(
                "scripts.generate_minimal_pair_benchmark.extract_piper_internal_phonemes",
                return_value={
                    "piper_internal_phonemes": [["t", "r", "i"]],
                    "piper_internal_phoneme_ids": [[1, 2, 3]],
                    "onnx_input_length": 3,
                    "ids_from_phoneme_id_map": True,
                },
            ),
            mock.patch("scripts.generate_minimal_pair_benchmark.synthesize_for_validation", return_value=[object()]),
            mock.patch("scripts.generate_minimal_pair_benchmark.validate_internal_ids_match", return_value=True),
            mock.patch("scripts.generate_minimal_pair_benchmark.synthesize_wav"),
            mock.patch("scripts.generate_minimal_pair_benchmark.validate_generated_wav", return_value=1.25),
        ]

    def test_arbitrary_manifest_path_output_dir_and_limit_work(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            manifest_path = tmp / "custom_manifest.jsonl"
            output_dir = tmp / "custom_outputs"
            self.write_manifest(manifest_path, count=2)

            patches = self.backend_mocks()
            with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6], patches[7], patches[8], patches[9], patches[10], patches[11], patches[12]:
                records = generate_minimal_pair_benchmark(
                    manifest_path=manifest_path,
                    output_dir=output_dir,
                    model_path=tmp / "model.onnx",
                    config_path=tmp / "model.onnx.json",
                    overwrite=False,
                    espeak_voice="en-us",
                    limit=1,
                )

            metadata_rows = [
                json.loads(line)
                for line in (output_dir / "metadata.jsonl").read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual(len(records), 1)
        self.assertEqual(len(metadata_rows), 1)
        self.assertEqual(metadata_rows[0]["pair_id"], "three__tree")
        self.assertEqual(metadata_rows[0]["audio_path"], "audio/mp100_0001.wav")
        self.assertEqual(metadata_rows[0]["audio_duration_sec"], 1.25)
        self.assertEqual(metadata_rows[0]["audio_validation_status"], "ok")
        self.assertIsNone(metadata_rows[0]["generation_error"])
        self.assertIn("piper_internal_phoneme_ids", metadata_rows[0])

    def test_dry_run_creates_no_audio_or_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            manifest_path = tmp / "manifest.jsonl"
            output_dir = tmp / "outputs"
            self.write_manifest(manifest_path, count=1)

            with mock.patch(
                "sys.argv",
                [
                    "generate_minimal_pair_benchmark.py",
                    "--manifest-path",
                    str(manifest_path),
                    "--output-dir",
                    str(output_dir),
                    "--dry-run",
                ],
            ):
                generate_main()

            self.assertFalse(output_dir.exists())

    def test_existing_output_files_are_not_overwritten_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            manifest_path = tmp / "manifest.jsonl"
            output_dir = tmp / "outputs"
            self.write_manifest(manifest_path, count=1)
            (output_dir / "audio").mkdir(parents=True)
            existing_wav = output_dir / "audio/mp100_0001.wav"
            existing_wav.write_bytes(b"existing")

            with self.assertRaisesRegex(FileExistsError, "already contains files"):
                generate_minimal_pair_benchmark(
                    manifest_path=manifest_path,
                    output_dir=output_dir,
                    model_path=tmp / "model.onnx",
                    config_path=tmp / "model.onnx.json",
                    overwrite=False,
                    espeak_voice="en-us",
                )


if __name__ == "__main__":
    unittest.main()
