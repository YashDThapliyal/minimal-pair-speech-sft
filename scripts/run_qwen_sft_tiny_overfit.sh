#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

python scripts/train_qwen_minimal_pair_sft.py \
  --train-path outputs/qwen_sft_minimal_pairs_1000/tiny_train.jsonl \
  --dev-path outputs/qwen_sft_minimal_pairs_1000/tiny_dev.jsonl \
  --output-dir outputs/qwen_sft_minimal_pairs_1000/checkpoints/tiny_overfit \
  --model-name Qwen/Qwen2.5-Omni-3B \
  --train-component thinker \
  --peft-wrapper generic \
  --max-train-examples 16 \
  --max-dev-examples 16 \
  --num-train-epochs 3 \
  --learning-rate 0.00001 \
  --batch-size 1 \
  --gradient-accumulation-steps 1 \
  --lora \
  --device cuda \
  --tiny-overfit
