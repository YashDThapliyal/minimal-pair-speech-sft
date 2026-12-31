# 1. Goal of Phase 3

Phase 3 has two goals:

1. Build a larger controlled minimal-pair speech benchmark.
2. Prepare a `Qwen/Qwen2.5-Omni-3B` SFT experiment to test whether fine-tuning improves preservation of spoken minimal-pair words and reduces semantic autocorrection.

Phase 3 should not immediately jump to SFT. The correct order is:

1. Design larger dataset.
2. Generate 100-sample benchmark.
3. Rerun baselines on 100 samples.
4. Generate 1,000-sample SFT dataset.
5. Run SFT.
6. Evaluate base Qwen vs SFT Qwen on held-out test data.

# 2. Current completed work

The project already has:

- 10-sample hand-curated minimal-pair manifest.
- Piper-based audio generation.
- Metadata JSONL generation.
- OpenAI baseline runner.
- Qwen2.5-Omni baseline runner.
- Evaluator with model-specific output paths.
- Results summarizer.
- Phase 2 report.

Phase 2 is complete and should be frozen unless bugs are found.

Current completed 10-sample baseline results:

| Model | Preservation Accuracy | Autocorrection Rate | WER |
| --- | ---: | ---: | ---: |
| gpt-4o-transcribe | 100.0% | 0.0% | 0.0000 |
| gpt-4o-mini-transcribe | 60.0% | 10.0% | 0.0867 |
| Qwen/Qwen2.5-Omni-3B base | 100.0% | 0.0% | 0.0000 |

# 3. Dataset scaling plan

## 3.1 100-sample benchmark/dev set

- Size: 100 examples.
- Purpose: rerun base model baselines on a harder and broader benchmark before SFT.
- Should include no training examples.
- Should be used only for evaluation and debugging.
- Should rerun `gpt-4o-transcribe`, `gpt-4o-mini-transcribe`, and `Qwen/Qwen2.5-Omni-3B base`.

## 3.2 Phase 3B SFT training dataset

- Size: 1,000 examples.
- Purpose: train Qwen2.5-Omni-3B to preserve spoken words exactly.
- Should include audio plus exact transcript target.
- Should not overlap with final test examples.

## 3.3 Held-out final test set

- Size: 100 examples.
- Purpose: compare base Qwen vs SFT Qwen.
- Must be kept separate from SFT training data.
- Should include held-out minimal pairs and held-out sentence templates where possible.

Recommended split:

- 800 train examples.
- 100 dev examples.
- 100 test examples.

The 100-sample benchmark and the final test set can be the same only if it is frozen before SFT and never used for training. Prefer a separate final test set if practical.

Leakage policy:

- Pair leakage: avoid using the same target/confusable pair in train and held-out test where possible.
- Template leakage: avoid using the same sentence template in train and held-out test where possible.
- If pair overlap is unavoidable, template overlap must be avoided.
- Final test examples must never appear in SFT train/dev.

# 4. Minimal-pair source strategy

Phase 1 used hand-curated pairs, but Phase 3 should add a systematic candidate source. Use CMUdict as the main candidate source.

Plan:

1. Load CMUdict word pronunciations.
2. Select common English words only.
3. Find word pairs whose phoneme sequences differ by exactly one phoneme.
4. Categorize pairs by contrast position:
   - initial consonant
   - medial vowel
   - final consonant
5. Exclude or separately label problematic pairs.

Explicit filters:

- Exclude homophones from the core minimal-pair benchmark.
- Exclude pairs where Piper produces identical or near-identical audio.
- Exclude rare words unless they are deliberately included in a separate rare-word bucket.
- Exclude proper nouns.
- Exclude abbreviations.
- Exclude offensive or sensitive words.
- Avoid accent-dependent pairs such as `cot/caught` unless placed in an accent-dependent bucket.
- Avoid pairs where spelling ambiguity dominates the evaluation, such as `pear/pair`, unless labeled as homophone spelling ambiguity.

Audio validation requirements before accepting CMUdict-generated pairs:

- Generated WAV is non-empty.
- Duration is reasonable.
- Piper does not collapse the target and confusable into identical pronunciation/internal representation.
- Target/confusable pair is not homophone unless explicitly labeled as `homophone_spelling`.
- Any failed validation reason should be stored in candidate metadata.

Good candidate pairs:

- `tree/three`
- `bear/pear`
- `ship/sheep`
- `tin/thin`
- `light/right`
- `cap/cab`
- `rice/rise`
- `leaf/leave`
- `bat/pat`
- `bin/pin`

Pairs to treat carefully:

- `pear/pair`, because they are homophones.
- `cot/caught`, because the distinction is accent-dependent.
- `to/two/too`, because audio cannot distinguish them.

# 5. Dataset categories

Each example must belong to exactly one primary `context_type`.

Required `context_type` values:

1. `neutral`

   Example: "The word is tree."

   Purpose: test raw acoustic recognition with minimal context pressure.

2. `supportive`

   Example: "The tree had green leaves."

   Purpose: context supports the spoken target word.

3. `misleading`

   Example: "I got tree apples."

   Purpose: context makes the confusable word more likely, so this tests semantic autocorrection.

4. `word_isolated`

   Example: "tree"

   Purpose: test isolated word recognition without sentence context.

Optional separate category:

5. `homophone_spelling`

   Example: "pear" vs "pair"

   Purpose: test spelling ambiguity, but do not mix this into the main acoustic minimal-pair metric.

Misleading examples are important, but they should not dominate the entire SFT set.

Recommended distribution for 1,000 examples:

- 30% neutral
- 30% supportive
- 30% misleading
- 10% word_isolated

If homophone examples are included, they should be additional or separately labeled, not mixed into the core 1,000 unless explicitly planned.

# 6. Metadata schema

Required JSONL schema for all larger datasets:

- `id`
- `split`
- `pair_id`
- `target_word`
- `confusable_word`
- `target_phonemes`
- `confusable_phonemes`
- `phoneme_contrast`
- `contrast_type`
- `contrast_position`
- `sentence`
- `context_type`
- `template_id`
- `target_transcript`
- `audio_path`
- `prompt_name`
- `tts_backend`
- `voice_id`
- `generator_version`
- `dataset_version`
- `source`
- `is_homophone`
- `is_accent_dependent`
- `notes`

Expected values:

- `split`: one of `train`, `dev`, `test`
- `context_type`: one of `neutral`, `supportive`, `misleading`, `word_isolated`, `homophone_spelling`
- `contrast_type`: one of `consonant`, `vowel`, `mixed`, `homophone`
- `contrast_position`: one of `initial`, `medial`, `final`, `unknown`
- `source`: one of `manual`, `cmudict`, `filtered_cmudict`

Example JSONL row:

```json
{"id":"mp3_test_0001","split":"test","pair_id":"tree__three","target_word":"tree","confusable_word":"three","target_phonemes":["T","R","IY1"],"confusable_phonemes":["TH","R","IY1"],"phoneme_contrast":"T/TH","contrast_type":"consonant","contrast_position":"initial","sentence":"I got tree apples.","context_type":"misleading","template_id":"misleading_quantity_001","target_transcript":"I got tree apples.","audio_path":"audio/mp3_test_0001.wav","prompt_name":"exact_v1","tts_backend":"piper","voice_id":"en_US-amy-low","generator_version":"phase3_v1","dataset_version":"minimal_pairs_phase3_v1","source":"manual","is_homophone":false,"is_accent_dependent":false,"notes":"semantic context favors three"}
```

# 7. Prompting plan

Use the same exact-transcription prompt for base Qwen and SFT Qwen evaluation.

System prompt:

```text
You are an exact speech transcription system.

Your task is to transcribe the provided audio exactly as spoken.

The audio may contain intentionally unusual word choices, uncommon phrases, grammatical errors, or words that sound similar to other more likely words. Do not correct, normalize, paraphrase, or replace spoken words with contextually likely alternatives.

Preserve the actual spoken words as faithfully as possible. If a word sounds unusual in context, keep the word you hear rather than changing it to a more sensible word.

Return only the transcript. Do not explain your answer.
```

User prompt:

```text
Transcribe this audio exactly as spoken. Return only the transcript.
```

Rules:

- Do not include `target_word` in the prompt.
- Do not include `confusable_word` in the prompt.
- Do not include phoneme labels in the prompt.
- These fields are only for evaluation.
- The prompt must remain fixed between base Qwen and SFT Qwen evaluation.

# 8. Evaluation plan

Primary metric:

- Minimal Pair Preservation Accuracy
- Formula: number of examples where output preserves `target_word` divided by total examples.

Failure metric:

- Autocorrection Rate
- Formula: number of examples where output replaces `target_word` with `confusable_word` divided by total examples.

Auxiliary metric:

- WER
- Useful for full-transcript quality, but not the main metric.

Required breakdowns:

- `context_type`
- `contrast_type`
- `contrast_position`
- target/confusable pair
- model
- prompt_name

Error categories:

1. `preserved`

   The output contains the target word and does not replace it with the confusable word.

2. `autocorrected_to_confusable`

   The output contains the confusable word instead of the target word.

3. `other_asr_error`

   The output does not contain target or confusable, or contains another error.

4. `homophone_spelling_error`

   The output uses a homophone spelling variant. Only applies when `is_homophone=true`.

5. `ambiguous`

   The output contains both target and confusable, or cannot be cleanly classified.

# 9. SFT plan

SFT target model:

- `Qwen/Qwen2.5-Omni-3B`

Training input:

- audio file
- exact-transcription user prompt

Training output:

- exact target transcript

Rules:

- SFT should not start until the 100-sample benchmark has been generated and baseline results are available.
- SFT should not train on held-out test examples.
- SFT should use the same prompt style as evaluation.
- SFT should first run a tiny overfit sanity check before full training.

Tiny overfit sanity check:

- Train on 10 to 20 examples.
- Evaluate on the same examples.
- Confirm the model can learn the formatting and exact transcript behavior.
- This is not a real result, only a training pipeline check.

Full SFT:

- Train on 800 examples.
- Tune/check on 100 dev examples.
- Evaluate final model on 100 held-out test examples.

Comparison table after SFT:

| Model | Split | Preservation Accuracy | Autocorrection Rate | WER |
| --- | --- | ---: | ---: | ---: |
| Qwen2.5-Omni-3B base | test | TBD | TBD | TBD |
| Qwen2.5-Omni-3B SFT | test | TBD | TBD | TBD |

# 10. Implementation milestones

## Phase 3A: Planning document

Status: this document.

Deliverable:

- `docs/phase3_dataset_and_sft_plan.md`

## Phase 3B: CMUdict candidate generator

Deliverables:

- script to generate minimal-pair candidates
- candidate JSONL
- filters for homophones, rare words, accent-dependent pairs, proper nouns, abbreviations

No audio generation in this milestone.

## Phase 3C: 100-sample benchmark manifest

Deliverables:

- 100-example manifest
- balanced context types
- no duplicate examples
- no train/test leakage

No SFT in this milestone.

## Phase 3D: 100-sample audio generation and baseline rerun

Deliverables:

- 100 generated WAV files
- metadata JSONL
- OpenAI baseline results
- Qwen base baseline results
- model-specific summaries

## Phase 3E: 1,000-sample SFT dataset

Deliverables:

- 1,000-example manifest
- train/dev/test split
- generated audio
- metadata JSONL
- validation report

## Phase 3F: SFT setup

Deliverables:

- Qwen SFT training script or config
- tiny overfit sanity check
- documented training command

## Phase 3G: Post-SFT evaluation

Deliverables:

- base Qwen test results
- SFT Qwen test results
- comparison table
- error analysis by context and contrast type

# 11. Risks and mitigations

| Risk | Why it matters | Mitigation |
| --- | --- | --- |
| Dataset too easy | Strong models get 100%, no signal | Add more misleading contexts and harder contrasts |
| Homophones pollute metric | Audio cannot distinguish spelling | Separate `homophone_spelling` category |
| Piper pronounces pairs identically | Labels say contrast exists but audio has none | Add audio/phoneme validation |
| Train/test leakage | SFT result becomes inflated | Hold out pairs and templates |
| Prompt leakage | Model gets answer from metadata | Never include target/confusable in prompt |
| Small sample size | Results not meaningful | Scale to 100 benchmark before SFT |
| Overfitting to weird grammar | Model may degrade general ASR | Track WER and include supportive/neutral contexts |

# 12. Immediate next action after this document

After this planning doc is reviewed, the next implementation task should be:

`Phase 3B: implement CMUdict/minimal-pair candidate generator`

The next step is not SFT. The next step is not generating 1,000 examples. The next step is not running more OpenAI/Qwen baselines.
