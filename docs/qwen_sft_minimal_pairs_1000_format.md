# Qwen SFT Minimal-Pair Dataset Format

This format step converts the generated 1,000-example minimal-pair audio metadata into train/dev/test JSONL files for Qwen SFT.

Input:

```bash
outputs/minimal_pairs_sft_1000/metadata.jsonl
```

Command:

```bash
python scripts/format_qwen_sft_dataset.py \
  --metadata-path outputs/minimal_pairs_sft_1000/metadata.jsonl \
  --output-dir outputs/qwen_sft_minimal_pairs_1000
```

Outputs:

```bash
outputs/qwen_sft_minimal_pairs_1000/train.jsonl
outputs/qwen_sft_minimal_pairs_1000/dev.jsonl
outputs/qwen_sft_minimal_pairs_1000/test.jsonl
outputs/qwen_sft_minimal_pairs_1000/dataset_summary.json
```

By default, the formatter references the existing generated WAV files and does not copy audio. Pass `--copy-audio` only if a self-contained output directory is needed.

Each row includes metadata fields for evaluation plus a `messages` list:

```json
[
  {"role": "system", "content": [{"type": "text", "text": "...exact transcription system prompt..."}]},
  {"role": "user", "content": [{"type": "audio", "audio": "outputs/minimal_pairs_sft_1000/audio/sft_train_0001.wav"}, {"type": "text", "text": "Transcribe this audio exactly as spoken. Return only the transcript."}]},
  {"role": "assistant", "content": "target transcript"}
]
```

The prompt text intentionally does not include `target_word`, `confusable_word`, or phoneme labels. Those fields remain outside `messages` as metadata for evaluation.
