#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

QWEN_MPS_PYTHON="${QWEN_MPS_PYTHON:-python}"
CONFIG="configs/qwen_targeted_multivoice_tiny_mps.yaml"
RUN_DIR="runs/qwen_targeted_sft_v2_multivoice/mps_smoke"

echo "Running a one-step MPS smoke test; this laptop cannot sustain a multi-example audio SFT run." >&2
"$QWEN_MPS_PYTHON" scripts/train_qwen_minimal_pair_sft.py \
  --config "$CONFIG" \
  --dry-run

echo "Starting a real one-step Thinker LoRA training check on MPS." >&2
"$QWEN_MPS_PYTHON" scripts/train_qwen_minimal_pair_sft.py \
  --train-path "$RUN_DIR/tiny_train.jsonl" \
  --dev-path "$RUN_DIR/tiny_dev.jsonl" \
  --output-dir "$RUN_DIR/checkpoints/adapter" \
  --model-name Qwen/Qwen2.5-Omni-3B \
  --train-component thinker \
  --torch-dtype float16 \
  --peft-wrapper generic \
  --num-train-epochs 1 \
  --learning-rate 0.00001 \
  --batch-size 1 \
  --gradient-accumulation-steps 1 \
  --lora \
  --device mps \
  --tiny-overfit
