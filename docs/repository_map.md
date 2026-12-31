# Repository map

This repository contains both an earlier general minimal-pair pipeline and the
current targeted Qwen SFT experiment.  The targeted multi-voice experiment is
the canonical experiment for the next fine-tuning run.

## Source of truth

| Area | Purpose | Version-control policy |
| --- | --- | --- |
| `src/` | Reusable synthesis, phoneme, metadata, and evaluation code | Track |
| `scripts/` | Small CLI entry points and dataset/probe builders | Track |
| `data/` | Versioned input manifests, validations, and summaries | Track |
| `docs/` | Design decisions, validations, and experiment handoffs | Track |
| `outputs/` | Generated WAVs, formatted training JSONL, predictions, scores | Local/generated; ignored |
| `runs/` | Checkpoints, adapters, TensorBoard logs, training records | Local/generated; ignored |
| `experiments/` | Optional local tool/voice environments and downloaded speech models | Local/generated; ignored |

`outputs/` is intentionally not reorganized in-place: manifest and formatted
JSONL rows store their audio paths.  Moving generated WAVs after generation
would silently invalidate a reproducible data artifact.  If an output needs a
new home, regenerate it with the builder rather than hand-moving it.

## Canonical experiment artifacts

| Artifact | Location | Role |
| --- | --- | --- |
| Target-text manifest | `data/qwen_targeted_sft_v2.jsonl` | 484 targeted train examples and 88 dev examples before voice expansion |
| Voice manifests | `data/qwen_targeted_sft_v2_multivoice/` | Lessac and Ryan expansions plus validation records |
| Train JSONL | `outputs/qwen_targeted_sft_v2_multivoice/combined/formatted/train.jsonl` | 1,452 audio/transcript SFT examples (484 texts × 3 voices) |
| Dev JSONL | `outputs/qwen_targeted_sft_v2_multivoice/combined/formatted/dev.jsonl` | 264 examples (88 texts × 3 voices) |
| Dataset summary | `outputs/qwen_targeted_sft_v2_multivoice/combined/dataset_summary.json` | Counts, voice balance, and validation state |
| Broad held-out probe | `outputs/qwen_failure_probe_288/qwen_eval.jsonl` | Generalization diagnostic |
| Focused held-out probe | `outputs/qwen_subweakness_probe_120/qwen_eval.jsonl` | Semantic-pressure weakness diagnostic |
| Multi-voice held-out probe | `outputs/qwen_multivoice_acoustic_probe/qwen_eval.jsonl` | Speaker-conditioned control |

## Earlier material (keep, but do not make it the default)

`minimal_pairs_10`, `minimal_pairs_100`, and `minimal_pairs_sft_1000` are
earlier baseline or broad-data artifacts.  They are valuable provenance and a
possible future ablation, but they are not the first training condition for the
current research question.  The old `qwen_sft_minimal_pairs_1000` training plan
and `run_qwen_sft_full_lora.sh` also point to that legacy data and CUDA; treat
them as reference only until deliberately updated and tested.

## Retention before removing speech models

Before deleting Piper/speech-model weights, keep a backup outside the repo of:

1. `data/qwen_targeted_sft_v2*.jsonl` and the two multivoice manifest files.
2. `outputs/qwen_targeted_sft_v2_multivoice/combined/` and the three held-out
   probe output directories.
3. The builder scripts listed in the current README and this repository's git
   history.

The generated training and evaluation WAVs are the expensive-to-recreate
assets.  Qwen fine-tuning and evaluation do not need Piper after those files
are retained.
