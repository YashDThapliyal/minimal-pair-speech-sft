#!/usr/bin/env python3
"""Qwen2.5-Omni SFT readiness and tiny-overfit harness."""

from __future__ import annotations

import argparse
import inspect
import json
import os
import re
import sys
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.format_qwen_sft_dataset import (
    prompt_leaks_answer,
    read_jsonl,
    text_parts,
)
from synthetic_phoneme_pipeline.io import write_json, write_jsonl


DEFAULT_MODEL_NAME = "Qwen/Qwen2.5-Omni-3B"
DEFAULT_OUTPUT_DIR = Path("outputs/qwen_sft_minimal_pairs_1000/checkpoints/tiny_overfit")
DEFAULT_TRAIN_COMPONENT = "thinker"
THINKER_CHECKPOINT_KEY_MAPPING = {r"^thinker\.": ""}
REQUIRED_ROW_FIELDS = (
    "id",
    "split",
    "audio_path",
    "target_transcript",
    "target_word",
    "confusable_word",
    "pair_id",
    "context_type",
    "context_subtype",
    "prompt_name",
    "messages",
)


@dataclass
class SftExample:
    row: dict[str, Any]
    audio_path: Path


@dataclass
class TrainComponent:
    model: Any
    component_name: str
    raw_allowed_keys: set[str]


def parse_scalar(value: str) -> Any:
    stripped = value.strip()
    lower = stripped.lower()
    if lower in {"true", "false"}:
        return lower == "true"
    if lower in {"null", "none"}:
        return None
    if (stripped.startswith('"') and stripped.endswith('"')) or (
        stripped.startswith("'") and stripped.endswith("'")
    ):
        return stripped[1:-1]
    try:
        if "." in stripped:
            return float(stripped)
        return int(stripped)
    except ValueError:
        return stripped


def load_simple_yaml(path: Path) -> dict[str, Any]:
    """Load the flat config YAML used by this harness without requiring PyYAML."""
    config: dict[str, Any] = {}
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if ":" not in line:
            raise ValueError(f"Invalid config line {line_number} in {path}: {raw_line}")
        key, value = line.split(":", 1)
        key = key.strip().replace("-", "_")
        if not key:
            raise ValueError(f"Invalid empty config key on line {line_number} in {path}")
        config[key] = parse_scalar(value)
    return config


def read_limited_jsonl(path: Path, limit: int | None) -> list[dict[str, Any]]:
    rows = read_jsonl(path)
    if limit is None:
        return rows
    if limit < 0:
        raise ValueError("Example limits must be non-negative")
    return rows[:limit]


def resolve_audio_path(row: dict[str, Any], jsonl_path: Path) -> Path:
    path = Path(row["audio_path"])
    if path.is_absolute():
        return path
    candidate = REPO_ROOT / path
    if candidate.exists():
        return candidate
    return jsonl_path.parent / path


def collect_prompt_text(messages: list[dict[str, Any]]) -> str:
    return " ".join(
        part
        for message in messages
        if message.get("role") in {"system", "user"}
        for part in text_parts(message.get("content"))
    )


def validate_messages(row: dict[str, Any], row_label: str) -> None:
    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) != 3:
        raise ValueError(f"{row_label} must contain exactly three messages")

    roles = [message.get("role") for message in messages]
    if roles != ["system", "user", "assistant"]:
        raise ValueError(f"{row_label} has unsupported message roles: {roles}")

    assistant_content = messages[2].get("content")
    if assistant_content != row["target_transcript"]:
        raise ValueError(f"{row_label} assistant content does not match target_transcript")

    if prompt_leaks_answer(messages, row["target_word"], row["confusable_word"]):
        raise ValueError(
            f"{row_label} leaks target/confusable word in system/user prompt text"
        )


def validate_row(row: dict[str, Any], jsonl_path: Path, row_index: int) -> SftExample:
    row_label = f"{jsonl_path}:{row_index}"
    for field in REQUIRED_ROW_FIELDS:
        if field not in row:
            raise ValueError(f"{row_label} missing required field: {field}")
    validate_messages(row, row_label)

    audio_path = resolve_audio_path(row, jsonl_path)
    if not audio_path.exists():
        raise FileNotFoundError(f"{row_label} missing audio: {audio_path}")
    if audio_path.suffix.lower() != ".wav":
        raise ValueError(f"{row_label} audio is not a WAV file: {audio_path}")
    if audio_path.stat().st_size == 0:
        raise ValueError(f"{row_label} audio file is empty: {audio_path}")

    return SftExample(row=row, audio_path=audio_path)


def load_sft_examples(path: Path, limit: int | None = None) -> list[SftExample]:
    rows = read_limited_jsonl(path, limit)
    return [validate_row(row, path, index) for index, row in enumerate(rows, start=1)]


def stratified_subset(
    examples: list[SftExample],
    limit: int | None,
    *,
    stratify_field: str = "context_type",
) -> list[SftExample]:
    if limit is None or limit >= len(examples):
        return examples
    if limit < 0:
        raise ValueError("Example limits must be non-negative")
    if limit == 0:
        return []

    preferred_order = ["neutral", "supportive", "misleading", "word_isolated"]
    buckets: dict[str, list[SftExample]] = defaultdict(list)
    for example in examples:
        buckets[str(example.row.get(stratify_field, "unknown"))].append(example)

    ordered_keys = [key for key in preferred_order if key in buckets]
    ordered_keys.extend(sorted(key for key in buckets if key not in set(ordered_keys)))
    if not ordered_keys:
        return []

    base = limit // len(ordered_keys)
    remainder = limit % len(ordered_keys)
    quotas = {
        key: min(len(buckets[key]), base + (1 if index < remainder else 0))
        for index, key in enumerate(ordered_keys)
    }

    selected: list[SftExample] = []
    for key in ordered_keys:
        selected.extend(buckets[key][: quotas[key]])

    bucket_offsets = dict(quotas)
    while len(selected) < limit:
        added = False
        for key in ordered_keys:
            offset = bucket_offsets[key]
            if offset < len(buckets[key]):
                selected.append(buckets[key][offset])
                bucket_offsets[key] += 1
                added = True
                if len(selected) == limit:
                    break
        if not added:
            break

    original_order = {id(example): index for index, example in enumerate(examples)}
    return sorted(selected, key=lambda example: original_order[id(example)])


def export_tiny_subsets(
    *,
    train_examples: list[SftExample],
    dev_examples: list[SftExample],
    output_dir: Path,
) -> dict[str, str | int]:
    output_dir.mkdir(parents=True, exist_ok=True)
    subset_dir = output_dir.parent.parent if output_dir.parent.name == "checkpoints" else output_dir
    train_path = subset_dir / "tiny_train.jsonl"
    dev_path = subset_dir / "tiny_dev.jsonl"
    write_jsonl(train_path, [example.row for example in train_examples])
    write_jsonl(dev_path, [example.row for example in dev_examples])
    return {
        "tiny_train_path": str(train_path),
        "tiny_dev_path": str(dev_path),
        "tiny_train_rows": len(train_examples),
        "tiny_dev_rows": len(dev_examples),
    }


def choose_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    try:
        import torch

        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except Exception:  # noqa: BLE001 - dry-run should stay dependency-light.
        pass
    return "cpu"


def row_summary(examples: Iterable[SftExample]) -> dict[str, int]:
    return field_summary(examples, "context_type")


def field_summary(examples: Iterable[SftExample], field: str) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for example in examples:
        key = str(example.row.get(field, "unknown"))
        counts[key] += 1
    return dict(sorted(counts.items()))


def dry_run_summary(
    *,
    train_examples: list[SftExample],
    dev_examples: list[SftExample],
    output_dir: Path,
    model_name: str,
    requested_device: str,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    device = choose_device(requested_device)
    tiny_paths = export_tiny_subsets(
        train_examples=train_examples,
        dev_examples=dev_examples,
        output_dir=output_dir,
    )

    first = train_examples[0] if train_examples else None
    first_prompt_text = collect_prompt_text(first.row["messages"]) if first else ""
    summary = {
        "mode": "dry_run",
        "model_name": model_name,
        "device": device,
        "train_rows_loaded": len(train_examples),
        "dev_rows_loaded": len(dev_examples),
        "train_context_counts": row_summary(train_examples),
        "dev_context_counts": row_summary(dev_examples),
        "train_context_subtype_counts": field_summary(train_examples, "context_subtype"),
        "dev_context_subtype_counts": field_summary(dev_examples, "context_subtype"),
        "first_train_id": first.row["id"] if first else None,
        "first_train_audio_path": str(first.audio_path) if first else None,
        "first_train_prompt_text_chars": len(first_prompt_text),
        "first_train_assistant_chars": len(first.row["target_transcript"]) if first else 0,
        "prompt_leak_free": True,
        "tiny_subset_export": tiny_paths,
        "training_started": False,
    }
    write_json(output_dir / "dry_run_summary.json", summary)
    return summary


def print_summary(summary: dict[str, Any]) -> None:
    print(f"Mode: {summary['mode']}")
    print(f"Model: {summary['model_name']}")
    print(f"Device: {summary['device']}")
    print(f"Train rows loaded: {summary['train_rows_loaded']}")
    print(f"Dev rows loaded: {summary['dev_rows_loaded']}")
    print(f"Train context counts: {summary['train_context_counts']}")
    print(f"Dev context counts: {summary['dev_context_counts']}")
    print(f"Train context subtype counts: {summary['train_context_subtype_counts']}")
    print(f"Dev context subtype counts: {summary['dev_context_subtype_counts']}")
    print(f"First train id: {summary['first_train_id']}")
    print(f"First train audio: {summary['first_train_audio_path']}")
    print(f"Prompt leak free: {summary['prompt_leak_free']}")
    print(f"Training started: {summary['training_started']}")
    tiny = summary["tiny_subset_export"]
    print(f"Tiny train: {tiny['tiny_train_path']} ({tiny['tiny_train_rows']} rows)")
    print(f"Tiny dev: {tiny['tiny_dev_path']} ({tiny['tiny_dev_rows']} rows)")
    if summary["device"] == "mps":
        print("MPS is available and selected for future tiny-overfit/full training.")


def find_subsequence(sequence: list[int], pattern: list[int]) -> int:
    if not pattern:
        return -1
    for start in range(0, len(sequence) - len(pattern) + 1):
        if sequence[start : start + len(pattern)] == pattern:
            return start
    return -1


def build_training_features(
    *,
    example: SftExample,
    processor: Any,
    process_mm_info: Any,
    device: str,
) -> dict[str, Any]:
    messages = example.row["messages"]
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )
    audios, images, videos = process_mm_info(messages, use_audio_in_video=False)
    inputs = processor(
        text=[text],
        audio=audios,
        images=images,
        videos=videos,
        return_tensors="pt",
        padding=True,
        use_audio_in_video=False,
    )

    input_ids = inputs["input_ids"][0].tolist()
    tokenizer = getattr(processor, "tokenizer", processor)
    target_ids = tokenizer(
        example.row["target_transcript"],
        add_special_tokens=False,
    )["input_ids"]
    target_start = find_subsequence(input_ids, target_ids)
    if target_start < 0:
        raise ValueError(f"Could not locate target transcript tokens for {example.row['id']}")

    labels = inputs["input_ids"].clone()
    labels[:, :target_start] = -100
    inputs["labels"] = labels

    if device != "cpu" and hasattr(inputs, "to"):
        inputs = inputs.to(device)
    return inputs


def forward_name(component: Any) -> str:
    forward = getattr(component, "forward", None)
    return getattr(forward, "__name__", "") if forward is not None else ""


def is_unimplemented_forward(component: Any) -> bool:
    return forward_name(component) == "_forward_unimplemented"


def forward_parameter_names(component: Any) -> set[str]:
    forward = getattr(component, "forward", None)
    if not callable(forward):
        raise ValueError(f"Selected train component {type(component).__name__} has no usable forward")
    if is_unimplemented_forward(component):
        raise ValueError(
            f"Selected train component {type(component).__name__} uses _forward_unimplemented"
        )

    signature = inspect.signature(forward)
    return {
        name
        for name, parameter in signature.parameters.items()
        if name != "self"
        and parameter.kind
        in {
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        }
    }


def input_keys(inputs: Any) -> set[str]:
    if hasattr(inputs, "keys"):
        return set(inputs.keys())
    if isinstance(inputs, dict):
        return set(inputs)
    raise ValueError(f"Prepared inputs must be mapping-like, got {type(inputs).__name__}")


def validate_inputs_for_component(
    *,
    inputs: Any,
    component: Any,
    component_name: str,
    accepted_keys: set[str] | None = None,
) -> None:
    accepted = accepted_keys if accepted_keys is not None else forward_parameter_names(component)
    keys = input_keys(inputs)
    unsupported = sorted(keys - accepted)
    if unsupported:
        accepted_preview = ", ".join(sorted(accepted))
        raise ValueError(
            f"Prepared inputs contain key(s) not accepted by {component_name}.forward: "
            f"{', '.join(unsupported)}. Accepted keys: {accepted_preview}"
        )


def select_train_component(model: Any, train_component: str) -> Any:
    if train_component == "thinker":
        thinker = getattr(model, "thinker", None)
        if thinker is None:
            raise ValueError("Qwen2.5-Omni training requires model.thinker, but it is missing")
        forward_parameter_names(thinker)
        return thinker
    if train_component == "model":
        forward_parameter_names(model)
        return model
    raise ValueError("--train-component must be one of: thinker, model")


def lora_config_kwargs(peft_wrapper: str) -> dict[str, Any]:
    if peft_wrapper not in {"generic", "causal_lm"}:
        raise ValueError("--peft-wrapper must be one of: generic, causal_lm")

    kwargs: dict[str, Any] = {
        "r": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.05,
        "bias": "none",
        "target_modules": [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    }
    if peft_wrapper == "causal_lm":
        kwargs["task_type"] = "CAUSAL_LM"
    return kwargs


def maybe_enable_lora(model: Any, lora: bool, peft_wrapper: str = "generic") -> Any:
    if not lora:
        return model
    try:
        from peft import LoraConfig, get_peft_model
    except ImportError as exc:
        raise RuntimeError("Install peft to use --lora for Qwen SFT") from exc

    config = LoraConfig(**lora_config_kwargs(peft_wrapper))
    return get_peft_model(model, config)


def prepare_train_model(
    *,
    model: Any,
    train_component: str,
    lora: bool,
    peft_wrapper: str,
    lora_fn: Any = maybe_enable_lora,
) -> TrainComponent:
    raw_train_model = select_train_component(model, train_component)
    raw_allowed_keys = forward_parameter_names(raw_train_model)
    component_name = f"model.{train_component}" if train_component != "model" else "model"
    train_model = lora_fn(raw_train_model, lora, peft_wrapper)
    return TrainComponent(
        model=train_model,
        component_name=component_name,
        raw_allowed_keys=raw_allowed_keys,
    )


def training_step(
    *,
    train_model: Any,
    inputs: Any,
    gradient_accumulation_steps: int,
    component_name: str,
    accepted_keys: set[str] | None = None,
) -> Any:
    validate_inputs_for_component(
        inputs=inputs,
        component=train_model,
        component_name=component_name,
        accepted_keys=accepted_keys,
    )
    try:
        outputs = train_model(**inputs)
    except TypeError as exc:
        if "unexpected keyword argument" in str(exc):
            raise RuntimeError(
                "PEFT wrapper rejected Qwen Omni multimodal inputs. "
                "Try --no-lora diagnostic or generic PEFT wrapper."
            ) from exc
        raise
    return outputs.loss / gradient_accumulation_steps


def inspect_model(
    *,
    model_name: str,
    torch_dtype: str,
) -> dict[str, Any]:
    from transformers import Qwen2_5OmniForConditionalGeneration

    dtype = torch_dtype_from_training_arg(torch_dtype)
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=dtype,
    )
    info = model_introspection_info(model)
    print(json.dumps(info, indent=2, default=str))
    return info


def model_introspection_info(model: Any) -> dict[str, Any]:
    thinker = getattr(model, "thinker", None)
    top_level_forward = forward_name(model) or None
    thinker_forward = forward_name(thinker) if thinker is not None else None
    return {
        "model_type": type(model).__name__,
        "has_thinker": thinker is not None,
        "has_talker": hasattr(model, "talker"),
        "has_disable_talker": hasattr(model, "disable_talker"),
        "top_level_forward": top_level_forward,
        "top_level_forward_unimplemented": is_unimplemented_forward(model),
        "thinker_type": type(thinker).__name__ if thinker is not None else None,
        "thinker_forward": thinker_forward,
        "thinker_forward_usable": (
            thinker is not None
            and callable(getattr(thinker, "forward", None))
            and not is_unimplemented_forward(thinker)
        ),
        "thinker_forward_parameters": (
            sorted(forward_parameter_names(thinker)) if thinker is not None else []
        ),
    }


def torch_dtype_from_training_arg(value: str) -> Any:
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


@contextmanager
def temporarily_disable_base_model_prefix(model_class: type[Any]) -> Iterable[None]:
    """Prevent Transformers from adding an unrelated ``model.`` checkpoint prefix.

    A standalone Qwen Omni Thinker has a ``model`` child module, so the generic
    loader mistakes the full Omni checkpoint for a base-model checkpoint and
    automatically prepends ``model.`` after ``THINKER_CHECKPOINT_KEY_MAPPING``
    strips ``thinker.``.  Temporarily clearing the class prefix keeps the
    mapped keys aligned with the standalone Thinker state dict.
    """
    original_prefix = model_class.base_model_prefix
    model_class.base_model_prefix = ""
    try:
        yield
    finally:
        model_class.base_model_prefix = original_prefix


def load_thinker_for_training(
    *,
    model_name: str,
    dtype: Any,
    device: str,
) -> Any:
    """Load only the Omni Thinker, omitting unused speech-generation weights.

    The full Omni checkpoint contains 8.76 GiB of Thinker weights plus 2.39
    GiB of Talker/token-to-waveform weights.  SFT and transcription use only
    the Thinker.  Streaming the Thinker directly to MPS avoids temporarily
    holding the entire wrapper on an 18 GB unified-memory machine.
    """
    from transformers import AutoConfig
    from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import (
        Qwen2_5OmniThinkerForConditionalGeneration,
    )

    omni_config = AutoConfig.from_pretrained(model_name)
    thinker_config = getattr(omni_config, "thinker_config", None)
    if thinker_config is None:
        raise ValueError(f"{model_name} does not expose an Omni thinker_config")

    load_kwargs: dict[str, Any] = {
        "config": thinker_config,
        "key_mapping": THINKER_CHECKPOINT_KEY_MAPPING,
        "torch_dtype": dtype,
    }
    if device == "mps":
        # ``device_map`` streams directly to unified MPS memory, avoiding a
        # second full CPU-resident copy during the transfer.
        load_kwargs["device_map"] = {"": "mps"}

    with temporarily_disable_base_model_prefix(Qwen2_5OmniThinkerForConditionalGeneration):
        thinker = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            model_name,
            **load_kwargs,
        )
    if device not in {"cpu", "mps"}:
        thinker.to(device)
    return thinker


def run_tiny_overfit(
    *,
    train_examples: list[SftExample],
    output_dir: Path,
    model_name: str,
    num_train_epochs: int,
    learning_rate: float,
    gradient_accumulation_steps: int,
    lora: bool,
    peft_wrapper: str,
    requested_device: str,
    torch_dtype: str,
    train_component: str,
    mode: str = "tiny_overfit",
) -> dict[str, Any]:
    if not train_examples:
        raise ValueError("No training examples provided")

    import torch
    from qwen_omni_utils import process_mm_info
    from transformers import Qwen2_5OmniProcessor

    device = choose_device(requested_device)
    if torch_dtype == "auto":
        if device == "mps":
            # Float32 does not fit the entire Omni model plus training state on
            # an 18 GB Apple Silicon laptop.  Use the same precision that made
            # local MPS inference viable; callers may still request float32
            # explicitly for a larger-memory machine.
            dtype = torch.float16
        elif device == "cuda":
            dtype = torch.bfloat16
        else:
            dtype = torch.float32
    else:
        dtype = torch_dtype_from_training_arg(torch_dtype)

    if train_component != "thinker":
        raise ValueError("Qwen Omni SFT supports only --train-component thinker")
    raw_train_model = load_thinker_for_training(
        model_name=model_name,
        dtype=dtype,
        device=device,
    )
    raw_allowed_keys = forward_parameter_names(raw_train_model)
    train_model = maybe_enable_lora(raw_train_model, lora, peft_wrapper)
    component_name = "model.thinker"
    train_model.train()

    processor = Qwen2_5OmniProcessor.from_pretrained(model_name)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in train_model.parameters() if parameter.requires_grad),
        lr=learning_rate,
    )
    optimizer.zero_grad(set_to_none=True)

    step = 0
    losses: list[float] = []
    for epoch in range(num_train_epochs):
        for example in train_examples:
            inputs = build_training_features(
                example=example,
                processor=processor,
                process_mm_info=process_mm_info,
                device=device,
            )
            loss = training_step(
                train_model=train_model,
                inputs=inputs,
                gradient_accumulation_steps=gradient_accumulation_steps,
                component_name=component_name,
                accepted_keys=raw_allowed_keys,
            )
            loss.backward()
            losses.append(float(loss.detach().cpu()) * gradient_accumulation_steps)
            if (step + 1) % gradient_accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if device == "mps":
                    # MPS keeps freed allocations in its cache.  With
                    # variable-length audio this can accumulate across steps
                    # until unified memory is compressed, even though LoRA
                    # itself has only a small trainable state.
                    torch.mps.empty_cache()
            step += 1

    if step % gradient_accumulation_steps != 0:
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if device == "mps":
            torch.mps.empty_cache()

    output_dir.mkdir(parents=True, exist_ok=True)
    train_model.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)
    summary = {
        "mode": mode,
        "model_name": model_name,
        "device": device,
        "torch_dtype": str(dtype),
        "train_rows_loaded": len(train_examples),
        "num_train_epochs": num_train_epochs,
        "learning_rate": learning_rate,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "lora": lora,
        "peft_wrapper": peft_wrapper,
        "train_component": train_component,
        "losses": losses,
        "training_started": True,
        "output_dir": str(output_dir),
    }
    write_json(output_dir / "tiny_overfit_summary.json", summary)
    return summary


def parse_args_with_config(parser: argparse.ArgumentParser) -> argparse.Namespace:
    """Apply YAML values as defaults while preserving every explicit CLI option.

    Applying configuration *after* ``parse_args`` cannot distinguish an omitted
    option from an explicit value equal to argparse's built-in default.  That
    made ``--gradient-accumulation-steps 1`` accidentally become the YAML value
    of eight.  Read ``--config`` first, set those values as parser defaults,
    then perform the real parse so command-line arguments always win.
    """
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", type=Path)
    config_args, _ = config_parser.parse_known_args()
    if config_args.config is not None:
        config = load_simple_yaml(config_args.config)
        parser.set_defaults(
            **{key: value for key, value in config.items() if any(
                action.dest == key for action in parser._actions
            )}
        )

    args = parser.parse_args()
    for path_key in ("train_path", "dev_path", "output_dir"):
        value = getattr(args, path_key, None)
        if isinstance(value, str):
            setattr(args, path_key, Path(value))
    return args


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate and tiny-overfit Qwen2.5-Omni on minimal-pair SFT data.",
    )
    parser.add_argument("--config", type=Path)
    parser.add_argument("--train-path", type=Path)
    parser.add_argument("--dev-path", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument(
        "--train-component",
        default=DEFAULT_TRAIN_COMPONENT,
        choices=("thinker", "model"),
        help="Component to train. Qwen2.5-Omni should use the thinker module.",
    )
    parser.add_argument(
        "--torch-dtype",
        default="auto",
        choices=("auto", "float16", "bfloat16", "float32"),
    )
    parser.add_argument(
        "--peft-wrapper",
        default="generic",
        choices=("generic", "causal_lm"),
        help=(
            "PEFT wrapping strategy. Qwen2.5-Omni defaults to generic so multimodal "
            "kwargs such as input_features are preserved."
        ),
    )
    parser.add_argument("--max-train-examples", type=int)
    parser.add_argument("--max-dev-examples", type=int)
    parser.add_argument("--num-train-epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--lora", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--device",
        default=os.environ.get("QWEN_SFT_DEVICE", "auto"),
        choices=("auto", "cpu", "mps", "cuda"),
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--tiny-overfit", action="store_true")
    parser.add_argument(
        "--inspect-model",
        action="store_true",
        help="Load the model and print top-level/thinker forward information, then exit.",
    )
    parser.add_argument(
        "--allow-full-sft",
        action="store_true",
        help="Explicitly allow a non-tiny training run. Intended for CUDA cloud jobs only.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parse_args_with_config(parser)

    if args.inspect_model:
        inspect_model(model_name=args.model_name, torch_dtype=args.torch_dtype)
        return

    if args.train_path is None or args.dev_path is None:
        raise ValueError("--train-path and --dev-path are required unless supplied by --config")

    if args.batch_size != 1 and args.tiny_overfit:
        raise ValueError("This initial tiny-overfit harness currently supports --batch-size 1")

    train_examples = stratified_subset(load_sft_examples(args.train_path), args.max_train_examples)
    dev_examples = stratified_subset(load_sft_examples(args.dev_path), args.max_dev_examples)

    if args.dry_run:
        summary = dry_run_summary(
            train_examples=train_examples,
            dev_examples=dev_examples,
            output_dir=args.output_dir,
            model_name=args.model_name,
            requested_device=args.device,
        )
        print_summary(summary)
        return

    if not args.tiny_overfit and not args.allow_full_sft:
        raise RuntimeError(
            "Refusing to start training without --tiny-overfit or --allow-full-sft. "
            "Run --dry-run first, then explicitly pass --tiny-overfit for the 8-16 "
            "example check. Use --allow-full-sft only on the reviewed cloud training path."
        )

    if args.tiny_overfit and len(train_examples) > 16:
        raise RuntimeError("--tiny-overfit should use at most 16 training examples")

    summary = run_tiny_overfit(
        train_examples=train_examples,
        output_dir=args.output_dir,
        model_name=args.model_name,
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        lora=args.lora,
        peft_wrapper=args.peft_wrapper,
        requested_device=args.device,
        torch_dtype=args.torch_dtype,
        train_component=args.train_component,
        mode="tiny_overfit" if args.tiny_overfit else "full_sft",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
