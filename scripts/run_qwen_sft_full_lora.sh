#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

echo "Legacy 1,000-row CUDA SFT launcher; not the current targeted multi-voice experiment." >&2
echo "Full LoRA SFT should only run after tiny overfit succeeds." >&2
echo "Set RUN_FULL_QWEN_SFT=1 to launch intentionally." >&2

if [[ "${RUN_FULL_QWEN_SFT:-0}" != "1" ]]; then
  exit 2
fi

python scripts/train_qwen_minimal_pair_sft.py \
  --train-path outputs/qwen_sft_minimal_pairs_1000/train.jsonl \
  --dev-path outputs/qwen_sft_minimal_pairs_1000/dev.jsonl \
  --output-dir outputs/qwen_sft_minimal_pairs_1000/checkpoints/full_lora \
  --model-name Qwen/Qwen2.5-Omni-3B \
  --train-component thinker \
  --peft-wrapper generic \
  --num-train-epochs 1 \
  --learning-rate 0.00001 \
  --batch-size 1 \
  --gradient-accumulation-steps 8 \
  --lora \
  --device cuda \
  --allow-full-sft
