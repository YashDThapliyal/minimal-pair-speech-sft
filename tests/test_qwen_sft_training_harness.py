from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.format_qwen_sft_dataset import build_messages
from scripts.train_qwen_minimal_pair_sft import (
    build_parser,
    dry_run_summary,
    lora_config_kwargs,
    load_sft_examples,
    load_simple_yaml,
    model_introspection_info,
    prepare_train_model,
    prompt_leaks_answer,
    read_jsonl,
    select_train_component,
    stratified_subset,
    THINKER_CHECKPOINT_KEY_MAPPING,
    temporarily_disable_base_model_prefix,
    training_step,
    validate_inputs_for_component,
)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def sft_row(
    *,
    item_id: str,
    split: str,
    audio_path: Path,
    target_word: str = "tree",
    confusable_word: str = "three",
    context_type: str = "neutral",
    context_subtype: str | None = None,
) -> dict:
    transcript = f"The word is {target_word}."
    subtype = context_subtype or context_type
    return {
        "id": item_id,
        "split": split,
        "audio_path": str(audio_path),
        "target_transcript": transcript,
        "target_word": target_word,
        "confusable_word": confusable_word,
        "pair_id": f"{target_word}__{confusable_word}",
        "context_type": context_type,
        "context_subtype": subtype,
        "prompt_name": "exact_v1",
        "messages": build_messages(str(audio_path), transcript),
    }


class QwenSftTrainingHarnessTests(unittest.TestCase):
    def make_fixture(self, tmp: Path) -> tuple[Path, Path]:
        audio_dir = tmp / "audio"
        audio_dir.mkdir()
        train_rows = []
        dev_rows = []
        for index in range(1, 3):
            wav = audio_dir / f"train_{index}.wav"
            wav.write_bytes(b"RIFFfakewav")
            train_rows.append(
                sft_row(
                    item_id=f"sft_train_{index:04d}",
                    split="train",
                    audio_path=wav,
                    target_word=f"tree{index}",
                    confusable_word=f"three{index}",
                )
            )
        for index in range(1, 3):
            wav = audio_dir / f"dev_{index}.wav"
            wav.write_bytes(b"RIFFfakewav")
            dev_rows.append(
                sft_row(
                    item_id=f"sft_dev_{index:04d}",
                    split="dev",
                    audio_path=wav,
                    target_word=f"ship{index}",
                    confusable_word=f"sheep{index}",
                )
            )

        train_path = tmp / "train.jsonl"
        dev_path = tmp / "dev.jsonl"
        write_jsonl(train_path, train_rows)
        write_jsonl(dev_path, dev_rows)
        return train_path, dev_path

    def make_stratified_fixture(self, tmp: Path) -> tuple[Path, Path]:
        audio_dir = tmp / "audio"
        audio_dir.mkdir()
        context_types = ["word_isolated", "neutral", "supportive", "misleading"]
        train_rows = []
        dev_rows = []
        for split, rows in (("train", train_rows), ("dev", dev_rows)):
            for context_type in context_types:
                for index in range(1, 5):
                    wav = audio_dir / f"{split}_{context_type}_{index}.wav"
                    wav.write_bytes(b"RIFFfakewav")
                    rows.append(
                        sft_row(
                            item_id=f"sft_{split}_{context_type}_{index:04d}",
                            split=split,
                            audio_path=wav,
                            target_word=f"{context_type}{index}",
                            confusable_word=f"conf{context_type}{index}",
                            context_type=context_type,
                            context_subtype=(
                                "generic_instructional"
                                if context_type == "misleading"
                                else context_type
                            ),
                        )
                    )
        train_path = tmp / "train.jsonl"
        dev_path = tmp / "dev.jsonl"
        write_jsonl(train_path, train_rows)
        write_jsonl(dev_path, dev_rows)
        return train_path, dev_path

    def test_jsonl_loading_validates_required_fields_and_audio(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            train_path, _dev_path = self.make_fixture(Path(tmpdir))

            examples = load_sft_examples(train_path, limit=1)

            self.assertEqual(len(examples), 1)
            self.assertTrue(examples[0].audio_path.exists())
            self.assertEqual(examples[0].row["messages"][2]["content"], examples[0].row["target_transcript"])

    def test_tiny_subset_export_works_in_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            train_path, dev_path = self.make_stratified_fixture(tmp)
            train_examples = stratified_subset(load_sft_examples(train_path), 16)
            dev_examples = stratified_subset(load_sft_examples(dev_path), 16)
            output_dir = tmp / "qwen/checkpoints/tiny_overfit"

            summary = dry_run_summary(
                train_examples=train_examples,
                dev_examples=dev_examples,
                output_dir=output_dir,
                model_name="Qwen/Qwen2.5-Omni-3B",
                requested_device="cpu",
            )

            self.assertFalse(summary["training_started"])
            self.assertEqual(summary["train_rows_loaded"], 16)
            self.assertEqual(summary["dev_rows_loaded"], 16)
            self.assertEqual(
                summary["train_context_counts"],
                {"misleading": 4, "neutral": 4, "supportive": 4, "word_isolated": 4},
            )
            self.assertEqual(
                summary["dev_context_counts"],
                {"misleading": 4, "neutral": 4, "supportive": 4, "word_isolated": 4},
            )
            self.assertEqual(
                summary["train_context_subtype_counts"],
                {
                    "generic_instructional": 4,
                    "neutral": 4,
                    "supportive": 4,
                    "word_isolated": 4,
                },
            )
            self.assertTrue((tmp / "qwen/tiny_train.jsonl").exists())
            self.assertTrue((tmp / "qwen/tiny_dev.jsonl").exists())
            self.assertTrue((output_dir / "dry_run_summary.json").exists())

    def test_stratified_subset_balances_context_types(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            train_path, _dev_path = self.make_stratified_fixture(tmp)

            examples = stratified_subset(load_sft_examples(train_path), 8)
            counts = {}
            for example in examples:
                context_type = example.row["context_type"]
                counts[context_type] = counts.get(context_type, 0) + 1

            self.assertEqual(
                counts,
                {"misleading": 2, "neutral": 2, "supportive": 2, "word_isolated": 2},
            )

    def test_prompt_leak_check_passes_for_formatted_messages(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            train_path, _dev_path = self.make_fixture(tmp)
            example = load_sft_examples(train_path, limit=1)[0]

            self.assertFalse(
                prompt_leaks_answer(
                    example.row["messages"],
                    example.row["target_word"],
                    example.row["confusable_word"],
                )
            )

    def test_missing_audio_is_detected(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            missing = tmp / "missing.wav"
            train_path = tmp / "train.jsonl"
            write_jsonl(
                train_path,
                [sft_row(item_id="sft_train_0001", split="train", audio_path=missing)],
            )

            with self.assertRaisesRegex(FileNotFoundError, "missing audio"):
                load_sft_examples(train_path)

    def test_config_files_parse_successfully(self) -> None:
        tiny = load_simple_yaml(Path("configs/qwen_sft_minimal_pairs_tiny.yaml"))
        full = load_simple_yaml(Path("configs/qwen_sft_minimal_pairs_full.yaml"))

        self.assertEqual(tiny["model_name"], "Qwen/Qwen2.5-Omni-3B")
        self.assertEqual(tiny["train_component"], "thinker")
        self.assertEqual(tiny["peft_wrapper"], "generic")
        self.assertEqual(tiny["max_train_examples"], 16)
        self.assertIsNone(full["max_train_examples"])
        self.assertEqual(full["train_component"], "thinker")
        self.assertEqual(full["peft_wrapper"], "generic")
        self.assertTrue(full["lora"])

    def test_targeted_mps_config_is_a_safe_float16_smoke_test(self) -> None:
        config = load_simple_yaml(Path("configs/qwen_targeted_multivoice_tiny_mps.yaml"))
        self.assertEqual(config["device"], "mps")
        self.assertEqual(config["torch_dtype"], "float16")
        self.assertEqual(config["max_train_examples"], 1)
        self.assertEqual(config["num_train_epochs"], 1)

    def test_thinker_checkpoint_mapping_strips_the_omni_wrapper_prefix(self) -> None:
        self.assertEqual(THINKER_CHECKPOINT_KEY_MAPPING, {r"^thinker\.": ""})

    def test_thinker_loader_prefix_guard_restores_the_model_class(self) -> None:
        class DummyModel:
            base_model_prefix = "model"

        with temporarily_disable_base_model_prefix(DummyModel):
            self.assertEqual(DummyModel.base_model_prefix, "")
        self.assertEqual(DummyModel.base_model_prefix, "model")

    def test_component_selection_chooses_thinker(self) -> None:
        class Thinker:
            def forward(self, input_ids=None, labels=None):
                return None

        class Model:
            def __init__(self) -> None:
                self.thinker = Thinker()

            def forward(self):  # pragma: no cover - should not be selected.
                return None

        model = Model()

        self.assertIs(select_train_component(model, "thinker"), model.thinker)

    def test_component_selection_rejects_missing_thinker(self) -> None:
        class Model:
            pass

        with self.assertRaisesRegex(ValueError, "model.thinker"):
            select_train_component(Model(), "thinker")

    def test_peft_applies_to_selected_thinker_not_wrapper(self) -> None:
        class Thinker:
            def forward(self, input_ids=None, labels=None):
                return None

        class Model:
            def __init__(self) -> None:
                self.thinker = Thinker()

        model = Model()
        calls = []

        def fake_lora(component, enabled, peft_wrapper):
            calls.append((component, enabled, peft_wrapper))
            return {"wrapped": component}

        train_component = prepare_train_model(
            model=model,
            train_component="thinker",
            lora=True,
            peft_wrapper="generic",
            lora_fn=fake_lora,
        )

        self.assertEqual(train_component.component_name, "model.thinker")
        self.assertEqual(train_component.model, {"wrapped": model.thinker})
        self.assertEqual(train_component.raw_allowed_keys, {"input_ids", "labels"})
        self.assertEqual(calls, [(model.thinker, True, "generic")])

    def test_training_step_calls_selected_component_forward(self) -> None:
        class Loss:
            def __truediv__(self, value):
                return ("loss_divided", value)

        class Outputs:
            loss = Loss()

        class TrainModel:
            def __init__(self) -> None:
                self.calls = []

            def forward(self, input_ids=None, labels=None):
                self.calls.append({"input_ids": input_ids, "labels": labels})
                return Outputs()

            __call__ = forward

        train_model = TrainModel()

        loss = training_step(
            train_model=train_model,
            inputs={"input_ids": [1, 2], "labels": [2]},
            gradient_accumulation_steps=4,
            component_name="model.thinker",
        )

        self.assertEqual(loss, ("loss_divided", 4))
        self.assertEqual(train_model.calls, [{"input_ids": [1, 2], "labels": [2]}])

    def test_unsupported_input_keys_fail_clearly(self) -> None:
        class TrainModel:
            def forward(self, input_ids=None, labels=None):
                return None

        with self.assertRaisesRegex(ValueError, "not accepted by model.thinker.forward"):
            validate_inputs_for_component(
                inputs={"input_ids": [1], "labels": [1], "bad_key": [0]},
                component=TrainModel(),
                component_name="model.thinker",
            )

    def test_raw_signature_validation_allows_multimodal_keys_after_wrapping(self) -> None:
        class WrappedTextOnlyModel:
            def forward(self, input_ids=None, attention_mask=None, labels=None):
                return None

        validate_inputs_for_component(
            inputs={
                "input_ids": [1],
                "input_features": [0.1],
                "attention_mask": [1],
                "feature_attention_mask": [1],
                "audio_feature_lengths": [10],
                "labels": [1],
            },
            component=WrappedTextOnlyModel(),
            component_name="model.thinker",
            accepted_keys={
                "input_ids",
                "input_features",
                "attention_mask",
                "feature_attention_mask",
                "audio_feature_lengths",
                "labels",
            },
        )

    def test_generic_peft_wrapper_is_default_and_omits_causal_lm_task_type(self) -> None:
        args = build_parser().parse_args(["--train-path", "train.jsonl", "--dev-path", "dev.jsonl"])
        generic_kwargs = lora_config_kwargs("generic")
        causal_kwargs = lora_config_kwargs("causal_lm")

        self.assertEqual(args.peft_wrapper, "generic")
        self.assertNotIn("task_type", generic_kwargs)
        self.assertEqual(causal_kwargs["task_type"], "CAUSAL_LM")

    def test_training_step_fallback_error_when_wrapper_rejects_audio_kwargs(self) -> None:
        class Loss:
            def __truediv__(self, value):
                return value

        class WrappedTextOnlyModel:
            def forward(self, input_ids=None, labels=None):
                return type("Outputs", (), {"loss": Loss()})()

            def __call__(self, **kwargs):
                unexpected = set(kwargs) - {"input_ids", "labels"}
                if unexpected:
                    raise TypeError(
                        f"forward() got an unexpected keyword argument '{sorted(unexpected)[0]}'"
                    )
                return self.forward(**kwargs)

        with self.assertRaisesRegex(RuntimeError, "PEFT wrapper rejected Qwen Omni multimodal inputs"):
            training_step(
                train_model=WrappedTextOnlyModel(),
                inputs={"input_ids": [1], "input_features": [0.1], "labels": [1]},
                gradient_accumulation_steps=1,
                component_name="model.thinker",
                accepted_keys={"input_ids", "input_features", "labels"},
            )

    def test_inspect_mode_exists_and_reports_thinker_usable(self) -> None:
        class Thinker:
            def forward(self, input_ids=None, input_features=None, labels=None):
                return None

        class Model:
            def __init__(self) -> None:
                self.thinker = Thinker()
                self.talker = object()

            def disable_talker(self):
                return None

            def forward(self):  # pragma: no cover - metadata only.
                return None

        Model.forward.__name__ = "_forward_unimplemented"

        args = build_parser().parse_args(["--inspect-model"])
        info = model_introspection_info(Model())

        self.assertTrue(args.inspect_model)
        self.assertTrue(info["top_level_forward_unimplemented"])
        self.assertTrue(info["thinker_forward_usable"])
        self.assertIn("input_features", info["thinker_forward_parameters"])


if __name__ == "__main__":
    unittest.main()
