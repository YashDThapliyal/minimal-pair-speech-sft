#!/usr/bin/env python3
"""Evaluate or dry-run a Qwen SFT checkpoint on formatted minimal-pair JSONL."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_qwen_minimal_pair_baseline import torch_dtype_from_arg
from scripts.train_qwen_minimal_pair_sft import SftExample, load_sft_examples, select_train_component
from synthetic_phoneme_pipeline.io import write_jsonl


DEFAULT_MODEL_NAME = "Qwen/Qwen2.5-Omni-3B"
DEFAULT_OUTPUT_PATH = Path("outputs/qwen_sft_minimal_pairs_1000/dev_eval_predictions.jsonl")
DEFAULT_TRAIN_COMPONENT = "thinker"


def replace_audio_path(messages: list[dict[str, Any]], audio_path: Path) -> list[dict[str, Any]]:
    patched: list[dict[str, Any]] = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            new_content = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "audio":
                    new_item = dict(item)
                    new_item["audio"] = str(audio_path)
                    new_content.append(new_item)
                else:
                    new_content.append(item)
            patched.append({**message, "content": new_content})
        else:
            patched.append(message)
    return patched


class QwenCheckpointEvaluator:
    def __init__(
        self,
        *,
        model_name: str,
        device_map: str,
        torch_dtype: str,
        disable_talker: bool,
        checkpoint_dir: Path | None,
        train_component: str,
    ) -> None:
        from qwen_omni_utils import process_mm_info
        from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

        dtype = torch_dtype_from_arg(torch_dtype)
        # Accelerate's ``device_map=auto`` is intended for heterogeneous CPU/GPU
        # placement.  On Apple Silicon it can offload this model to CPU/disk even
        # when MPS is available.  ``--device-map mps`` deliberately means a
        # single-device load, followed by an explicit MPS transfer.
        self.input_device: str | None = None
        if device_map == "mps":
            import torch

            if not torch.backends.mps.is_available():
                raise RuntimeError(
                    "MPS was requested but is unavailable. Run outside a sandbox "
                    "that blocks Metal, or choose --device-map auto/cpu."
                )
            self.model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
                model_name,
                torch_dtype=dtype,
                device_map=None,
            ).to("mps")
            self.input_device = "mps"
        else:
            self.model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
                model_name,
                torch_dtype=dtype,
                device_map=device_map,
            )
        if disable_talker and hasattr(self.model, "disable_talker"):
            self.model.disable_talker()
        if checkpoint_dir is not None:
            adapted_component = load_peft_adapter_on_component(
                model=self.model,
                checkpoint_dir=checkpoint_dir,
                train_component=train_component,
            )
            if train_component == "model":
                self.model = adapted_component
        self.processor = Qwen2_5OmniProcessor.from_pretrained(model_name)
        self.process_mm_info = process_mm_info

    def transcribe(self, example: SftExample, max_new_tokens: int) -> str:
        prompt_messages = replace_audio_path(example.row["messages"][:2], example.audio_path)
        text = self.processor.apply_chat_template(
            prompt_messages,
            add_generation_prompt=True,
            tokenize=False,
        )
        audios, images, videos = self.process_mm_info(prompt_messages, use_audio_in_video=False)
        inputs = self.processor(
            text=text,
            audio=audios,
            images=images,
            videos=videos,
            return_tensors="pt",
            padding=True,
            use_audio_in_video=False,
        )
        if self.input_device is not None and hasattr(inputs, "to"):
            inputs = inputs.to(self.input_device)
        elif hasattr(self.model, "device") and hasattr(inputs, "to"):
            inputs = inputs.to(self.model.device)
        generated = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            return_audio=False,
        )
        if isinstance(generated, tuple):
            generated = generated[0]
        input_ids = inputs.get("input_ids") if hasattr(inputs, "get") else inputs["input_ids"]
        generated_ids = [
            output_ids[len(input_row):]
            for input_row, output_ids in zip(input_ids, generated)
        ]
        decoded = self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        return decoded[0].strip() if decoded else ""


def load_peft_adapter_on_component(
    *,
    model: Any,
    checkpoint_dir: Path,
    train_component: str = DEFAULT_TRAIN_COMPONENT,
) -> Any:
    from peft import PeftModel

    raw_component = select_train_component(model, train_component)
    adapted_component = PeftModel.from_pretrained(raw_component, checkpoint_dir)
    if train_component == "thinker":
        model.thinker = adapted_component
    elif train_component == "model":
        # Returning the adapted top-level model is supported for completeness, but
        # Qwen2.5-Omni SFT checkpoints should target the Thinker module.
        return adapted_component
    else:
        raise ValueError("--train-component must be one of: thinker, model")
    return adapted_component


def prediction_row(
    *,
    example: SftExample,
    model_name: str,
    prediction: str,
    error: str | None = None,
) -> dict[str, Any]:
    row = example.row
    output = {
        "id": row["id"],
        "audio_path": row["audio_path"],
        "target_transcript": row["target_transcript"],
        "target_word": row["target_word"],
        "confusable_word": row["confusable_word"],
        "pair_id": row["pair_id"],
        "context_type": row["context_type"],
        "context_subtype": row["context_subtype"],
        "model": model_name,
        "prompt_name": row["prompt_name"],
        "prediction": prediction,
        "model_output": prediction,
    }
    if error is not None:
        output["error"] = error
    return output


def run_evaluation(
    *,
    eval_path: Path,
    model_name: str,
    output_path: Path,
    limit: int | None,
    dry_run: bool,
    device_map: str,
    torch_dtype: str,
    disable_talker: bool,
    max_new_tokens: int,
    checkpoint_every: int | None = None,
    checkpoint_dir: Path | None = None,
    train_component: str = DEFAULT_TRAIN_COMPONENT,
) -> list[dict[str, Any]]:
    examples = load_sft_examples(eval_path, limit)
    evaluator = None
    if not dry_run:
        evaluator = QwenCheckpointEvaluator(
            model_name=model_name,
            device_map=device_map,
            torch_dtype=torch_dtype,
            disable_talker=disable_talker,
            checkpoint_dir=checkpoint_dir,
            train_component=train_component,
        )

    predictions: list[dict[str, Any]] = []
    for example in examples:
        print(f"[{example.row['id']}] evaluating {model_name}")
        if dry_run:
            predictions.append(
                prediction_row(
                    example=example,
                    model_name=model_name,
                    prediction="",
                    error="dry_run",
                )
            )
            continue
        try:
            prediction = evaluator.transcribe(example, max_new_tokens=max_new_tokens)
            predictions.append(
                prediction_row(
                    example=example,
                    model_name=model_name,
                    prediction=prediction,
                )
            )

        except Exception as exc:  # noqa: BLE001 - preserve per-example failures.
            predictions.append(
                prediction_row(
                    example=example,
                    model_name=model_name,
                    prediction="",
                    error=str(exc),
                )
            )

        if checkpoint_every is not None and len(predictions) % checkpoint_every == 0:
            write_jsonl(output_path, predictions)
            print(f"Checkpointed {len(predictions)} prediction row(s) to {output_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_path, predictions)
    print(f"Wrote {len(predictions)} prediction row(s) to {output_path}")
    if dry_run:
        print("Dry run only: Qwen checkpoint was not loaded and no inference was run.")
    return predictions


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate a Qwen SFT checkpoint on formatted minimal-pair SFT JSONL.",
    )
    parser.add_argument("--eval-path", type=Path, required=True)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument(
        "--train-component",
        default=DEFAULT_TRAIN_COMPONENT,
        choices=("thinker", "model"),
        help="Component that the optional PEFT checkpoint adapts.",
    )
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--device-map",
        default="auto",
        help="Accelerate device map, or 'mps' for an explicit all-MPS load on Apple Silicon.",
    )
    parser.add_argument("--torch-dtype", default="auto")
    parser.add_argument(
        "--disable-talker",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        help="Write completed predictions every N examples during a long evaluation.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run_evaluation(
        eval_path=args.eval_path,
        model_name=args.model_name,
        output_path=args.output_path,
        limit=args.limit,
        dry_run=args.dry_run,
        device_map=args.device_map,
        torch_dtype=args.torch_dtype,
        disable_talker=args.disable_talker,
        max_new_tokens=args.max_new_tokens,
        checkpoint_every=args.checkpoint_every,
        checkpoint_dir=args.checkpoint_dir,
        train_component=args.train_component,
    )


if __name__ == "__main__":
    main()
