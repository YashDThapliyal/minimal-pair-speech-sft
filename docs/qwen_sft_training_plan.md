# Legacy 1,000-row Qwen SFT training plan

> **Status:** retained for provenance, not the current experiment.  It uses
> `outputs/qwen_sft_minimal_pairs_1000/` and a CUDA-first workflow.  For the
> next run, use the targeted multi-voice dataset and held-out probe protocol in
> [current_targeted_sft_experiment.md](current_targeted_sft_experiment.md).

Phase 3H/3I adds a training-readiness harness for `Qwen/Qwen2.5-Omni-3B`, plus cloud training and post-SFT evaluation prep. It is intentionally staged so the data path, audio loading, prompt formatting, and label construction can be checked before any full SFT run.

An Apple M3 Pro MacBook Pro with 18GB RAM is suitable for dataset preparation, validation, formatting, and dry-run checks. Full Qwen2.5-Omni-3B audio SFT is not recommended locally. Tiny-overfit and full LoRA SFT should run on a CUDA cloud GPU.

## Inputs

Formatted SFT dataset:

```text
outputs/qwen_sft_minimal_pairs_1000/train.jsonl
outputs/qwen_sft_minimal_pairs_1000/dev.jsonl
outputs/qwen_sft_minimal_pairs_1000/test.jsonl
```

The training harness uses the existing `messages` field:

* system message: exact transcription instruction
* user message: WAV audio plus exact transcription request
* assistant message: `target_transcript`

`target_word` and `confusable_word` remain metadata only. They must not be added to the prompt.

For Qwen2.5-Omni, training targets the Thinker module. The top-level `Qwen2_5OmniForConditionalGeneration` wrapper is still loaded so the model is initialized normally and `model.disable_talker()` can run, but LoRA and the forward pass are applied to `model.thinker`. The top-level Omni wrapper forward is not used for training because it is `_forward_unimplemented`.

The raw Qwen Omni Thinker accepts multimodal audio inputs such as `input_features`, `feature_attention_mask`, and `audio_feature_lengths`. Standard text-only PEFT wrapping with `TaskType.CAUSAL_LM` can expose a text-only forward signature and reject those audio fields. For this reason, the Qwen Omni harness uses generic PEFT wrapping by default:

```bash
--peft-wrapper generic
```

The harness captures the raw Thinker forward signature before PEFT wrapping, validates prepared inputs against that raw multimodal signature, then forwards through the PEFT-wrapped Thinker. If the wrapper still rejects audio kwargs, rerun a diagnostic tiny pass with:

```bash
--no-lora
```

Inspect the model structure on a CUDA machine:

```bash
python scripts/train_qwen_minimal_pair_sft.py \
  --model-name Qwen/Qwen2.5-Omni-3B \
  --inspect-model
```

## Dry Run

Run this first:

```bash
python scripts/train_qwen_minimal_pair_sft.py \
  --train-path outputs/qwen_sft_minimal_pairs_1000/train.jsonl \
  --dev-path outputs/qwen_sft_minimal_pairs_1000/dev.jsonl \
  --output-dir outputs/qwen_sft_minimal_pairs_1000/checkpoints/tiny_overfit \
  --train-component thinker \
  --peft-wrapper generic \
  --max-train-examples 16 \
  --max-dev-examples 16 \
  --dry-run
```

The dry run:

* validates required JSONL fields
* checks each referenced WAV exists and is non-empty
* checks system/user prompt text does not leak `target_word` or `confusable_word`
* exports tiny subsets:
  * `outputs/qwen_sft_minimal_pairs_1000/tiny_train.jsonl`
  * `outputs/qwen_sft_minimal_pairs_1000/tiny_dev.jsonl`
* writes:
  * `outputs/qwen_sft_minimal_pairs_1000/checkpoints/tiny_overfit/dry_run_summary.json`

On an Apple Silicon Mac such as an M3 Pro MacBook Pro, the harness selects `mps` when PyTorch reports that MPS is available. You can force a device with `--device mps`, `--device cpu`, or `--device cuda`.

Tiny subset export is stratified by `context_type`. With 16 examples, the target is:

* 4 neutral
* 4 supportive
* 4 misleading
* 4 word_isolated

If exact balance is impossible, the harness gets as close as possible and reports the actual `context_type` and `context_subtype` distributions in `dry_run_summary.json`.

## Tiny Overfit

Run only after the dry run succeeds:

```bash
python scripts/train_qwen_minimal_pair_sft.py \
  --train-path outputs/qwen_sft_minimal_pairs_1000/train.jsonl \
  --dev-path outputs/qwen_sft_minimal_pairs_1000/dev.jsonl \
  --output-dir outputs/qwen_sft_minimal_pairs_1000/checkpoints/tiny_overfit \
  --train-component thinker \
  --peft-wrapper generic \
  --max-train-examples 16 \
  --max-dev-examples 16 \
  --num-train-epochs 3 \
  --tiny-overfit
```

The tiny overfit run is only a pipeline sanity check. It is not a benchmark result.

Cloud helper script:

```bash
bash scripts/run_qwen_sft_tiny_overfit.sh
```

This should be the first real training step and should use only 8-16 examples.

## Full LoRA SFT

Full LoRA SFT should only happen after tiny overfit succeeds and the tiny checkpoint/evaluation path is reviewed. Use a CUDA cloud GPU.

Guarded helper script:

```bash
RUN_FULL_QWEN_SFT=1 bash scripts/run_qwen_sft_full_lora.sh
```

The script intentionally exits unless `RUN_FULL_QWEN_SFT=1` is set.

## Post-SFT Evaluation Dry Run

Before loading a checkpoint, validate the evaluation JSONL and output schema:

```bash
python scripts/evaluate_qwen_sft_checkpoint.py \
  --eval-path outputs/qwen_sft_minimal_pairs_1000/dev.jsonl \
  --model-name Qwen/Qwen2.5-Omni-3B \
  --output-path outputs/qwen_sft_minimal_pairs_1000/dev_eval_dry_run_predictions.jsonl \
  --limit 8 \
  --dry-run
```

Dry-run mode validates:

* eval JSONL structure
* WAV paths
* prompt leak constraints
* metadata fields required by `scripts/evaluate_minimal_pair_outputs.py`

It writes evaluator-compatible prediction rows but does not load Qwen or run inference.

## Tiny-Overfit Checkpoint Evaluation

After `bash scripts/run_qwen_sft_tiny_overfit.sh` succeeds, evaluate the saved Thinker LoRA adapter by passing `--checkpoint-dir`:

```bash
python scripts/evaluate_qwen_sft_checkpoint.py \
  --eval-path outputs/qwen_sft_minimal_pairs_1000/tiny_train.jsonl \
  --model-name Qwen/Qwen2.5-Omni-3B \
  --checkpoint-dir outputs/qwen_sft_minimal_pairs_1000/checkpoints/tiny_overfit \
  --output-path outputs/qwen_sft_minimal_pairs_1000/tiny_overfit_tiny_train_predictions.jsonl \
  --limit 16
```

Checkpoint loading uses the same architecture as training:

1. load the full Qwen2.5-Omni wrapper
2. disable the talker if available
3. select `model.thinker`
4. load the PEFT adapter onto `model.thinker`
5. generate through the full wrapper, now using the adapted Thinker

Score limited or subset prediction files with `--allow-prediction-subset`:

```bash
python scripts/evaluate_minimal_pair_outputs.py \
  --metadata-path outputs/minimal_pairs_sft_1000/metadata.jsonl \
  --predictions-path outputs/qwen_sft_minimal_pairs_1000/tiny_overfit_tiny_train_predictions.jsonl \
  --scored-output-path outputs/qwen_sft_minimal_pairs_1000/tiny_overfit_tiny_train_scored_outputs.jsonl \
  --summary-output-path outputs/qwen_sft_minimal_pairs_1000/tiny_overfit_tiny_train_summary.json \
  --allow-prediction-subset
```

## Configs

Tiny overfit config:

```text
configs/qwen_sft_minimal_pairs_tiny.yaml
```

Full SFT scaffold:

```text
configs/qwen_sft_minimal_pairs_full.yaml
```

The full config should not be used until the tiny overfit succeeds and the checkpoint/evaluation workflow is reviewed.

## Safety

The script refuses to start training unless `--tiny-overfit` or the explicit `--allow-full-sft` cloud-training flag is passed. Full SFT should be launched only after the tiny overfit confirms data loading, audio processing, and exact-transcript label construction.
