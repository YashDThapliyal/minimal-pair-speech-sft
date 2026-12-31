# Pipeline reference

This repository builds a synthetic speech data pipeline for generating audio with phoneme-aware supervision.

The main workflow is:

```text
text lines -> eSpeak IPA-style labels -> Piper internal phoneme IDs -> Piper audio -> metadata.jsonl
```

The current production-facing entrypoint is a batch CLI. It takes a text file where each non-empty line is one utterance, generates one wav per utterance, and writes one supervised-label row per wav in `metadata.jsonl`.

## Setup

From the repository root:

```bash
python -m venv experiments/piper_compatibility/.venv
source experiments/piper_compatibility/.venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r experiments/piper_compatibility/requirements.txt -c experiments/piper_compatibility/constraints.txt
brew install espeak-ng
mkdir -p experiments/piper_compatibility/models
curl -L -o experiments/piper_compatibility/models/en_US-amy-low.onnx https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/amy/low/en_US-amy-low.onnx
curl -L -o experiments/piper_compatibility/models/en_US-amy-low.onnx.json https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/amy/low/en_US-amy-low.onnx.json
```

## Batch Generation

Run the scalable data generator from the repository root:

```bash
python -m synthetic_phoneme_pipeline generate \
  --input experiments/piper_compatibility/samples.txt \
  --output-dir runs/smoke_test \
  --model experiments/piper_compatibility/models/en_US-amy-low.onnx \
  --config experiments/piper_compatibility/models/en_US-amy-low.onnx.json \
  --overwrite
```

Input format:

- one non-empty line equals one generated sample
- blank lines are skipped
- output IDs are assigned as `sample_000000`, `sample_000001`, and so on

## Output Layout

Each run is written as a self-contained dataset folder:

```text
runs/smoke_test/
  audio/
    sample_000000.wav
    sample_000001.wav
  metadata.jsonl
  run_config.json
  report.md
```

`metadata.jsonl` is the supervised-label manifest. Each line is a complete JSON record for one wav file:

```json
{"uttid":"sample_000000","input_line_number":1,"text":"I want three apples.","audio_path":"audio/sample_000000.wav","phonemes_espeak_ipa":"...","piper_internal_phoneme_ids":[[1,0]],"duration_sec":1.792}
```

The association is:

```text
metadata.jsonl row -> audio_path -> wav file
```

This format is easy to stream, parse, split into train/dev/test sets, and load in later ML code.

## Experiments

The `experiments/` folder contains the research and demo work that led to the main pipeline:

- `experiments/piper_compatibility/`: original Piper/eSpeak compatibility demo and internal phoneme inspection.
- `experiments/minimal_pair_contrasts/`: controlled English minimal-pair contrast generation.
- `experiments/glm_tts_compatibility/`: GLM-TTS exploration notebook.

These are kept separate from the main batch pipeline so the repository reads as a data generator first, with experiments as supporting history.

## Phase 1 Minimal-Pair Benchmark

The Phase 1 benchmark is a hand-curated 10-example case study for testing whether an audio-language model preserves the word that was actually spoken or autocorrects to a context-likely confusable word.

The committed input manifest is:

```text
data/minimal_pairs_10.jsonl
```

It contains five true acoustic-contrast pairs in both directions: `tree/three`, `pear/bear`, `ship/sheep`, `tin/thin`, and `light/right`. Generated WAVs and run metadata are local artifacts under `outputs/` and are not committed.

Generate the benchmark from the repository root:

```bash
python scripts/generate_minimal_pair_benchmark.py \
  --manifest data/minimal_pairs_10.jsonl \
  --output-dir outputs/minimal_pairs_10 \
  --model experiments/piper_compatibility/models/en_US-amy-low.onnx \
  --config experiments/piper_compatibility/models/en_US-amy-low.onnx.json \
  --overwrite
```

The generator writes:

```text
outputs/minimal_pairs_10/
  audio/
    mp_0001.wav
    ...
  metadata.jsonl
  run_config.json
```

Each metadata row preserves the manifest fields and adds the generated `audio_path`, `duration_sec`, `sample_rate`, eSpeak/Piper phoneme fields, model/config paths, and `generation_backend`.

To evaluate any baseline model, create a predictions JSONL file with one row per example:

```json
{"id":"mp_0001","model_output":"I got tree apples."}
```

The predictions can come from Gemini, OpenAI, Qwen, or manual transcription. The evaluator format stays provider-agnostic so API-backed and manually collected baselines can share the same scoring script.

Score the predictions:

```bash
python scripts/evaluate_minimal_pair_outputs.py \
  --metadata outputs/minimal_pairs_10/metadata.jsonl \
  --predictions outputs/minimal_pairs_10/predictions.jsonl \
  --output outputs/minimal_pairs_10/scored_outputs.jsonl \
  --summary outputs/minimal_pairs_10/summary.json
```

The evaluator lowercases and strips punctuation for whole-word matching. `preserved_target` is true when the target word appears in the model output. `autocorrected` is true only when the confusable word appears and the target word does not. If both words appear, `preserved_target` is true, `autocorrected` is false, and `ambiguous_or_extra` is true. It prints the preservation accuracy, autocorrection rate, ambiguous/extra count, and dependency-free WER, and also saves `summary.json`.

### Phase 2A: OpenAI Baseline

The OpenAI baseline sends each generated WAV file to an OpenAI transcription model and writes evaluator-compatible prediction JSONL. It uses `OPENAI_API_KEY` from the environment and never logs the key.

```bash
export OPENAI_API_KEY="..."

python scripts/run_openai_minimal_pair_baseline.py \
  --model gpt-4o-transcribe \
  --metadata-path outputs/minimal_pairs_10/metadata.jsonl \
  --output-path outputs/minimal_pairs_10/openai_gpt4o_transcribe_predictions.jsonl \
  --limit 10
```

Cheaper comparison:

```bash
python scripts/run_openai_minimal_pair_baseline.py \
  --model gpt-4o-mini-transcribe \
  --metadata-path outputs/minimal_pairs_10/metadata.jsonl \
  --output-path outputs/minimal_pairs_10/openai_gpt4o_mini_transcribe_predictions.jsonl \
  --limit 10
```

Evaluate:

```bash
python scripts/evaluate_minimal_pair_outputs.py \
  --metadata-path outputs/minimal_pairs_10/metadata.jsonl \
  --predictions-path outputs/minimal_pairs_10/openai_gpt4o_transcribe_predictions.jsonl \
  --scored-output-path outputs/minimal_pairs_10/openai_gpt4o_transcribe_scored_outputs.jsonl \
  --summary-output-path outputs/minimal_pairs_10/openai_gpt4o_transcribe_summary.json
```

Evaluate the mini comparison:

```bash
python scripts/evaluate_minimal_pair_outputs.py \
  --metadata-path outputs/minimal_pairs_10/metadata.jsonl \
  --predictions-path outputs/minimal_pairs_10/openai_gpt4o_mini_transcribe_predictions.jsonl \
  --scored-output-path outputs/minimal_pairs_10/openai_gpt4o_mini_transcribe_scored_outputs.jsonl \
  --summary-output-path outputs/minimal_pairs_10/openai_gpt4o_mini_transcribe_summary.json
```

Expected OpenAI output files:

```text
outputs/minimal_pairs_10/openai_gpt4o_transcribe_predictions.jsonl
outputs/minimal_pairs_10/openai_gpt4o_mini_transcribe_predictions.jsonl
outputs/minimal_pairs_10/openai_gpt4o_transcribe_scored_outputs.jsonl
outputs/minimal_pairs_10/openai_gpt4o_transcribe_summary.json
outputs/minimal_pairs_10/openai_gpt4o_mini_transcribe_scored_outputs.jsonl
outputs/minimal_pairs_10/openai_gpt4o_mini_transcribe_summary.json
```

Print a compact baseline results table:

```bash
python scripts/summarize_minimal_pair_results.py \
  --summary outputs/minimal_pairs_10/openai_gpt4o_transcribe_summary.json \
  --summary outputs/minimal_pairs_10/openai_gpt4o_mini_transcribe_summary.json \
  --summary outputs/minimal_pairs_10/qwen2_5_omni_3b_base_summary.json
```

Observed Phase 2 baseline results:

| Model | Total | Preservation Accuracy | Autocorrection Rate | Ambiguous/Extra | Average WER | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| gpt-4o-transcribe | 10 | 100.0% | 0.0% | 0 | 0.0000 | No autocorrections |
| gpt-4o-mini-transcribe | 10 | 60.0% | 10.0% | 0 | 0.0867 | Autocorrected tree -> three |
| Qwen/Qwen2.5-Omni-3B | 10 | 100.0% | 0.0% | 0 | 0.0000 | No autocorrections |

`gpt-4o-transcribe` preserved all 10 target minimal-pair words. `gpt-4o-mini-transcribe` produced useful failure cases. The key failure is `mp_0001`: the target transcript was `I got tree apples.`, but the model output `I got three apples.` This is exactly the semantic autocorrection behavior the benchmark is designed to detect.

Other mini-model non-preservation cases should be interpreted separately from target-confusable autocorrection. `pear -> pair` is likely a homophone/spelling ambiguity and should be treated separately from true acoustic minimal-pair errors in later dataset design. `ship -> ships` and `tin -> 10` are ASR non-preservation errors, but they are not counted as target-confusable autocorrections under the current metric.

The base `Qwen/Qwen2.5-Omni-3B` audio model also preserved all 10 target minimal-pair words on this small benchmark. The 10-sample baseline comparison is complete; do not start SFT or larger-scale generation until the next experiment plan is defined.

### Phase 2B: Qwen2.5-Omni-3B Base Baseline

The `Qwen/Qwen2.5-Omni-3B` base baseline has been run on the same 10-sample benchmark. Do not implement SFT until the next experiment plan is defined.

This benchmark requires real audio input. Do not use a text-only Ollama model such as a regular `qwen2.5:3b` route; that would test text completion rather than audio transcription. If Ollama does not provide an audio-capable Qwen2.5-Omni route locally, use the Hugging Face Transformers script.

Install the local Qwen dependencies in an environment suitable for your hardware:

```bash
python -m pip install "transformers>=4.56.0" accelerate soundfile qwen-omni-utils
```

Run the base-model baseline:

```bash
python scripts/run_qwen_minimal_pair_baseline.py \
  --metadata-path outputs/minimal_pairs_10/metadata.jsonl \
  --output-path outputs/minimal_pairs_10/qwen2_5_omni_3b_base_predictions.jsonl \
  --limit 10
```

The Qwen runner uses `Qwen2_5OmniForConditionalGeneration`, `Qwen2_5OmniProcessor`, and `process_mm_info` from `qwen_omni_utils`, passes the WAV path as audio input, calls generation with `return_audio=False`, and calls `model.disable_talker()` when available. It uses the same exact-transcription system and user prompts as the OpenAI baseline and does not include `target_word` or `confusable_word` in the prompt.

Useful local-inference options:

```bash
python scripts/run_qwen_minimal_pair_baseline.py \
  --device-map auto \
  --torch-dtype auto \
  --max-new-tokens 64 \
  --disable-talker
```

Evaluate:

```bash
python scripts/evaluate_minimal_pair_outputs.py \
  --metadata-path outputs/minimal_pairs_10/metadata.jsonl \
  --predictions-path outputs/minimal_pairs_10/qwen2_5_omni_3b_base_predictions.jsonl \
  --scored-output-path outputs/minimal_pairs_10/qwen2_5_omni_3b_base_scored_outputs.jsonl \
  --summary-output-path outputs/minimal_pairs_10/qwen2_5_omni_3b_base_summary.json
```

Expected Qwen output files:

```text
outputs/minimal_pairs_10/qwen2_5_omni_3b_base_predictions.jsonl
outputs/minimal_pairs_10/qwen2_5_omni_3b_base_scored_outputs.jsonl
outputs/minimal_pairs_10/qwen2_5_omni_3b_base_summary.json
```

Both Phase 2 scripts use the same exact-transcription prompt and intentionally do not include `target_word` or `confusable_word` in the model prompt. Those fields are copied into prediction rows only for evaluation, to avoid answer leakage during inference.

## Phase 3B: CMUdict Candidate Generation

The next dataset-scaling step is an offline CMUdict minimal-pair candidate generator. Place local source files at:

```text
external/cmudict/cmudict.dict
external/wordlists/common_words.txt
```

`external/` is ignored by git and should not be committed. The generator does not download anything, generate audio, run Piper, run OpenAI/Qwen, or start SFT. It only creates candidate word-pair metadata for later review and audio validation.

Run from the repository root:

```bash
python scripts/generate_cmudict_minimal_pair_candidates.py \
  --cmudict-path external/cmudict/cmudict.dict \
  --common-words-path external/wordlists/common_words.txt \
  --output-path data/cmudict_minimal_pair_candidates.jsonl
```

The default paths are the same as the command above, so this is equivalent:

```bash
python scripts/generate_cmudict_minimal_pair_candidates.py
```

Useful options:

```bash
python scripts/generate_cmudict_minimal_pair_candidates.py --dry-run
python scripts/generate_cmudict_minimal_pair_candidates.py --max-pairs 200
python scripts/generate_cmudict_minimal_pair_candidates.py --include-homophones
python scripts/generate_cmudict_minimal_pair_candidates.py --include-non-core
python scripts/generate_cmudict_minimal_pair_candidates.py --blocklist-path data/filters/custom_blocklist.txt
```

Expected output:

```text
data/cmudict_minimal_pair_candidates.jsonl
```

Each row contains `pair_id`, `word_a`, `word_b`, `phonemes_a`, `phonemes_b`, `phoneme_contrast`, `contrast_type`, `contrast_position`, `num_phoneme_differences`, `source`, `is_homophone`, `is_accent_dependent`, `filter_status`, `quality_label`, `quality_flags`, `is_core_clean`, and `notes`. Homophones are excluded by default and only included with `--include-homophones`.

The default core filter uses [data/filters/non_core_words.json](data/filters/non_core_words.json) plus local rules to avoid obvious quality confounds in the first SFT dataset: very short tokens, sensitive/adult/anatomical terms, proper names, abbreviations or nonstandard tokens, homophone spelling cases, accent-dependent pairs, and known borderline acoustic pairs. These words are not permanently banned; pass `--include-non-core` to include labeled non-core candidates for separate analysis.

## Phase 3C: 100-Sample Benchmark Manifest

Build the sentence-level 100-example manifest from the CMUdict candidate pairs:

```bash
python scripts/build_minimal_pair_benchmark_manifest.py \
  --candidates-path data/cmudict_minimal_pair_candidates.jsonl \
  --output-path data/minimal_pairs_100.jsonl \
  --num-examples 100 \
  --seed 13
```

The default paths are the same as the command above:

```bash
python scripts/build_minimal_pair_benchmark_manifest.py
```

Expected output:

```text
data/minimal_pairs_100.jsonl
```

This phase only creates a text/metadata manifest with future expected audio paths under `outputs/minimal_pairs_100/audio/`. It does not generate audio, run Piper, run OpenAI/Qwen baselines, or start SFT. The next step after this manifest is reviewed is audio generation for `data/minimal_pairs_100.jsonl`.

## Phase 3D Part 1: 100-Sample Audio Generation

Generate WAV files and Piper metadata for the 100-sample manifest:

```bash
python scripts/generate_minimal_pair_benchmark.py \
  --manifest-path data/minimal_pairs_100.jsonl \
  --output-dir outputs/minimal_pairs_100
```

Expected outputs:

```text
outputs/minimal_pairs_100/audio/
outputs/minimal_pairs_100/metadata.jsonl
outputs/minimal_pairs_100/run_config.json
```

This step only synthesizes the 100 WAV files and writes metadata. It does not run OpenAI, Qwen, or SFT. By default the script refuses to overwrite an existing output directory or WAV files; pass `--overwrite` only when intentionally regenerating the run.

Useful options:

```bash
python scripts/generate_minimal_pair_benchmark.py \
  --manifest-path data/minimal_pairs_100.jsonl \
  --output-dir outputs/minimal_pairs_100 \
  --limit 5 \
  --dry-run
```

After audio validation, the next step is rerunning the OpenAI and Qwen baseline scripts on `outputs/minimal_pairs_100/metadata.jsonl`.

## Phase 3D Part 3: 100-Sample Error Analysis

After the 100-sample baseline outputs have been scored, generate the comparison and error-analysis report:

```bash
python scripts/analyze_minimal_pair_errors.py \
  --metadata-path outputs/minimal_pairs_100/metadata.jsonl \
  --scored-output outputs/minimal_pairs_100/openai_gpt4o_transcribe_scored_outputs.jsonl \
  --scored-output outputs/minimal_pairs_100/openai_gpt4o_mini_transcribe_scored_outputs.jsonl \
  --scored-output outputs/minimal_pairs_100/qwen2_5_omni_3b_base_scored_outputs.jsonl \
  --output-markdown docs/minimal_pair_100_error_analysis.md \
  --output-json outputs/minimal_pairs_100/error_analysis_summary.json
```

Expected outputs:

```text
docs/minimal_pair_100_error_analysis.md
outputs/minimal_pairs_100/error_analysis_summary.json
```

This step only reads existing scored outputs and writes reports. It does not generate audio, rerun OpenAI/Qwen, or start SFT.

## Phase 3E: 1,000-Example SFT Manifest

Build the 1,000-example train/dev/test SFT manifest from the CMUdict candidate pairs:

```bash
python scripts/build_minimal_pair_sft_manifest.py \
  --candidates-path data/cmudict_minimal_pair_candidates.jsonl \
  --output-path data/minimal_pairs_sft_1000.jsonl \
  --num-examples 1000 \
  --seed 13
```

Expected output:

```text
data/minimal_pairs_sft_1000.jsonl
```

This step only creates the text/metadata manifest. It does not generate audio, run Piper, run OpenAI/Qwen baselines, or start SFT. The intended split is `800 train`, `100 dev`, and `100 test`, with an approximate `30% neutral`, `30% supportive`, `30% misleading`, and `10% word_isolated` context distribution. Audio generation for the 1,000-example SFT dataset is the next step after manifest review.

By default, the SFT builder includes only `core_clean` candidates. Use `--include-non-core` only for a deliberate diagnostic dataset.

Validate the manifest before generating audio:

```bash
python scripts/validate_minimal_pair_manifest.py \
  --manifest-path data/minimal_pairs_sft_1000.jsonl \
  --output-markdown docs/minimal_pairs_sft_1000_manifest_validation.md \
  --output-json data/minimal_pairs_sft_1000_validation.json
```

The validator reports split/context counts, duplicate rows, train/test leakage, short/nonstandard/proper-name/sensitive words, homophones, accent-dependent examples, repeated pair IDs, and examples needing review. It does not fail by default; pass `--fail-on-issues` to make issues exit nonzero.

## Phase 3H: Qwen SFT Readiness

After the 1,000-example audio dataset has been generated and formatted for Qwen SFT, run the training-readiness dry run:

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

Expected dry-run outputs:

```text
outputs/qwen_sft_minimal_pairs_1000/tiny_train.jsonl
outputs/qwen_sft_minimal_pairs_1000/tiny_dev.jsonl
outputs/qwen_sft_minimal_pairs_1000/checkpoints/tiny_overfit/dry_run_summary.json
```

The dry run validates JSONL fields, WAV paths, message roles, assistant targets, and prompt leakage. It does not load Qwen or start training. On Apple Silicon, the harness selects `mps` when PyTorch reports MPS is available; use `--device mps` to force it.

The tiny subsets are stratified by `context_type`; with 16 examples, the target is 4 neutral, 4 supportive, 4 misleading, and 4 word_isolated examples.

Tiny overfit command, to run only after explicitly deciding to start the sanity-check training:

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

Config scaffolds:

```text
configs/qwen_sft_minimal_pairs_tiny.yaml
configs/qwen_sft_minimal_pairs_full.yaml
```

Full SFT should not be run until the tiny overfit path has been reviewed and verified.

For Qwen2.5-Omni, the training harness loads the full Omni wrapper, disables the talker if available, and trains/calls `model.thinker`. LoRA is applied to the Thinker module, not the top-level wrapper. Qwen Omni uses generic PEFT wrapping by default because text-only `CAUSAL_LM` PEFT wrapping can reject multimodal audio fields such as `input_features` and `feature_attention_mask`.

Cloud tiny-overfit helper:

```bash
bash scripts/run_qwen_sft_tiny_overfit.sh
```

Full LoRA SFT is intended for CUDA cloud GPUs, not an M3 Pro 18GB laptop. The full helper is guarded and only launches if `RUN_FULL_QWEN_SFT=1` is set:

```bash
RUN_FULL_QWEN_SFT=1 bash scripts/run_qwen_sft_full_lora.sh
```

Dry-run the post-SFT evaluation harness without loading Qwen:

```bash
python scripts/evaluate_qwen_sft_checkpoint.py \
  --eval-path outputs/qwen_sft_minimal_pairs_1000/dev.jsonl \
  --model-name Qwen/Qwen2.5-Omni-3B \
  --output-path outputs/qwen_sft_minimal_pairs_1000/dev_eval_dry_run_predictions.jsonl \
  --limit 8 \
  --dry-run
```

Evaluate a tiny-overfit Thinker LoRA checkpoint:

```bash
python scripts/evaluate_qwen_sft_checkpoint.py \
  --eval-path outputs/qwen_sft_minimal_pairs_1000/tiny_train.jsonl \
  --model-name Qwen/Qwen2.5-Omni-3B \
  --checkpoint-dir outputs/qwen_sft_minimal_pairs_1000/checkpoints/tiny_overfit \
  --output-path outputs/qwen_sft_minimal_pairs_1000/tiny_overfit_tiny_train_predictions.jsonl \
  --limit 16
```

For limited prediction files, score only the predicted subset:

```bash
python scripts/evaluate_minimal_pair_outputs.py \
  --metadata-path outputs/minimal_pairs_sft_1000/metadata.jsonl \
  --predictions-path outputs/qwen_sft_minimal_pairs_1000/tiny_overfit_tiny_train_predictions.jsonl \
  --scored-output-path outputs/qwen_sft_minimal_pairs_1000/tiny_overfit_tiny_train_scored_outputs.jsonl \
  --summary-output-path outputs/qwen_sft_minimal_pairs_1000/tiny_overfit_tiny_train_summary.json \
  --allow-prediction-subset
```

## Tests

Run the lightweight helper tests from the repository root:

```bash
python -m unittest discover -s tests
```
