# Minimal-Pair Phase 2 Baseline Report

This report summarizes the completed 10-sample synthetic speech minimal-pair baseline evaluation.

## Benchmark

- Manifest: `data/minimal_pairs_10.jsonl`
- Metadata: `outputs/minimal_pairs_10/metadata.jsonl`
- Audio: `outputs/minimal_pairs_10/audio/mp_0001.wav` through `mp_0010.wav`
- Prompt policy: exact transcription only; `target_word` and `confusable_word` are not included in model prompts.

## Results

| Model | Total | Preservation Accuracy | Autocorrection Rate | Ambiguous/Extra | Average WER | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| gpt-4o-transcribe | 10 | 100.0% | 0.0% | 0 | 0.0000 | No autocorrections |
| gpt-4o-mini-transcribe | 10 | 60.0% | 10.0% | 0 | 0.0867 | Autocorrected tree -> three |
| Qwen/Qwen2.5-Omni-3B | 10 | 100.0% | 0.0% | 0 | 0.0000 | No autocorrections |

## Interpretation

`gpt-4o-transcribe` and base `Qwen/Qwen2.5-Omni-3B` preserved all 10 target minimal-pair words in this small benchmark.

`gpt-4o-mini-transcribe` produced the clearest semantic autocorrection failure:

- `mp_0001`: target `tree`, confusable `three`, model output `I got three apples.`

Other non-preservation errors from `gpt-4o-mini-transcribe` should be tracked separately from target-confusable autocorrection:

- `mp_0003`: `pear -> pair`, likely a homophone/spelling ambiguity.
- `mp_0005`: `ship -> ships`, an ASR non-preservation error.
- `mp_0007`: `tin -> 10`, an ASR non-preservation error.

## Status

The 10-sample baseline comparison is complete. The next research step should be planned explicitly before scaling to more examples or starting SFT.
