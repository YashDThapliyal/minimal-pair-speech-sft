#!/usr/bin/env python3
"""Run a Qwen2.5-Omni audio baseline for the minimal-pair benchmark."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Callable


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from synthetic_phoneme_pipeline.io import write_jsonl
from scripts.evaluate_minimal_pair_outputs import read_jsonl
from scripts.run_openai_minimal_pair_baseline import (
    PROMPT_NAME,
    SYSTEM_PROMPT,
    USER_PROMPT,
    audio_path_for_row,
    metadata_subset,
)


DEFAULT_MODEL_ID = "Qwen/Qwen2.5-Omni-3B"
DEFAULT_OUTPUT_PATH = Path("outputs/minimal_pairs_10/qwen2_5_omni_3b_base_predictions.jsonl")


def torch_dtype_from_arg(value: str) -> Any:
    if value == "auto":
        return "auto"

    import torch

    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    if value not in dtype_map:
        raise ValueError("--torch-dtype must be one of: auto, float16, bfloat16, float32")
    return dtype_map[value]


def build_qwen_conversation(audio_path: Path) -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {
            "role": "user",
            "content": [
                {"type": "audio", "audio": str(audio_path)},
                {"type": "text", "text": USER_PROMPT},
            ],
        },
    ]


class QwenOmniRunner:
    def __init__(
        self,
        *,
        model_id: str,
        device_map: str,
        torch_dtype: str,
        disable_talker: bool,
    ) -> None:
        from qwen_omni_utils import process_mm_info
        from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

        dtype = torch_dtype_from_arg(torch_dtype)
        self.model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=dtype,
            device_map=device_map,
        )
        if disable_talker and hasattr(self.model, "disable_talker"):
            self.model.disable_talker()
        self.processor = Qwen2_5OmniProcessor.from_pretrained(model_id)
        self.process_mm_info = process_mm_info

    def transcribe(self, audio_path: Path, max_new_tokens: int) -> str:
        conversation = build_qwen_conversation(audio_path)
        text = self.processor.apply_chat_template(
            conversation,
            add_generation_prompt=True,
            tokenize=False,
        )
        audios, images, videos = self.process_mm_info(conversation, use_audio_in_video=False)
        inputs = self.processor(
            text=text,
            audio=audios,
            images=images,
            videos=videos,
            return_tensors="pt",
            padding=True,
            use_audio_in_video=False,
        )

        if hasattr(self.model, "device") and hasattr(inputs, "to"):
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


def build_prediction_row(
    *,
    row: dict[str, Any],
    model_id: str,
    prediction: str,
    error: str | None = None,
) -> dict[str, Any]:
    output = {
        "id": row["id"],
        "audio_path": row["audio_path"],
        "target_transcript": row["target_transcript"],
        "target_word": row["target_word"],
        "confusable_word": row["confusable_word"],
        "context_type": row["context_type"],
        "model": model_id,
        "prompt_name": PROMPT_NAME,
        "system_prompt": SYSTEM_PROMPT,
        "user_prompt": USER_PROMPT,
        "prediction": prediction,
        "model_output": prediction,
    }
    if error is not None:
        output["error"] = error
    return output


def run_qwen_baseline(
    *,
    metadata_path: Path,
    output_path: Path,
    model_id: str,
    limit: int | None,
    device_map: str,
    torch_dtype: str,
    disable_talker: bool,
    max_new_tokens: int,
    dry_run: bool,
    runner_factory: Callable[[], Any] | None = None,
) -> list[dict[str, Any]]:
    records = metadata_subset(read_jsonl(metadata_path), limit)
    predictions: list[dict[str, Any]] = []
    runner = None if dry_run else (
        runner_factory()
        if runner_factory is not None
        else QwenOmniRunner(
            model_id=model_id,
            device_map=device_map,
            torch_dtype=torch_dtype,
            disable_talker=disable_talker,
        )
    )

    for row in records:
        audio_path = audio_path_for_row(metadata_path, row)
        print(f"[{row['id']}] Qwen {model_id}")

        if dry_run:
            predictions.append(
                build_prediction_row(
                    row=row,
                    model_id=model_id,
                    prediction="",
                    error="dry_run",
                )
            )
            continue

        try:
            if not audio_path.exists() or audio_path.stat().st_size == 0:
                raise FileNotFoundError(f"Missing or empty audio file: {audio_path}")
            prediction = runner.transcribe(audio_path, max_new_tokens=max_new_tokens)
            predictions.append(
                build_prediction_row(
                    row=row,
                    model_id=model_id,
                    prediction=prediction,
                )
            )
        except Exception as exc:  # noqa: BLE001 - keep benchmark runs inspectable.
            predictions.append(
                build_prediction_row(
                    row=row,
                    model_id=model_id,
                    prediction="",
                    error=str(exc),
                )
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_path, predictions)
    print(f"Wrote {len(predictions)} prediction row(s) to {output_path}")
    return predictions


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Qwen2.5-Omni-3B audio baseline on minimal-pair WAV files.",
    )
    parser.add_argument(
        "--metadata-path",
        type=Path,
        default=Path("outputs/minimal_pairs_10/metadata.jsonl"),
    )
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--torch-dtype", default="auto")
    parser.add_argument(
        "--disable-talker",
        dest="disable_talker",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run_qwen_baseline(
        metadata_path=args.metadata_path,
        output_path=args.output_path,
        model_id=args.model_id,
        limit=args.limit,
        device_map=args.device_map,
        torch_dtype=args.torch_dtype,
        disable_talker=args.disable_talker,
        max_new_tokens=args.max_new_tokens,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
