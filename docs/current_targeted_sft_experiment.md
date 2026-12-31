# Current targeted multi-voice SFT experiment

## Question

Can Qwen2.5-Omni-3B learn to transcribe the acoustically spoken minimal-pair
word rather than replace it with the semantically more likely alternative?

This is a transcript SFT experiment.  The spoken-word and confusable-word
phoneme relationship is controlled in the metadata and the audio generation;
the training target is the exact transcript.  A later phoneme-auxiliary
condition can test whether exposing phoneme notation in the target/prompt adds
value beyond audio-to-transcript SFT.

## Training data

The canonical formatted data are:

* `outputs/qwen_targeted_sft_v2_multivoice/combined/formatted/train.jsonl` —
  1,452 rows.
* `outputs/qwen_targeted_sft_v2_multivoice/combined/formatted/dev.jsonl` —
  264 rows.

They expand 484 vetted train texts and 88 development texts across three
voices (Amy, Lessac, and Ryan).  They cover 11 minimal pairs in both
directions: tree/three, tin/thin, bat/pat, fan/van, lock/rock, pen/pin,
pool/pull, cap/cab, rice/rise, leaf/leave, and bet/bed.

Examples use semantic-pressure, neutral, supportive, and word-isolated
contexts.  The data deliberately emphasize the directions and conditions that
the base model found difficult while preserving different held-out texts for
evaluation.

## Base-model evidence motivating the data

| Held-out set | Rows | Preservation | Direct paired substitution |
| --- | ---: | ---: | ---: |
| Broad failure probe | 288 | 72.2% | 11.5% |
| Focused semantic-pressure probe | 120 | 65.0% | 26.7% |
| Focused misleading slice | 30 | 23.3% | 66.7% |
| Multi-voice acoustic control | 144 | 71.5% | 19.4% |

The multi-voice control showed speaker-conditioned failures: for example,
`pin → pen` and `cab → cap` remained especially error-prone for some voices.
This is why the SFT set has balanced voices instead of simply adding more Amy
audio.

## Evaluation protocol

Evaluate the untouched sets above before and after SFT using the same prompt,
decoding settings, and scorer.  Report minimal-pair preservation accuracy,
paired-substitution/autocorrection rate, and optional WER.  The main claim is
supported if the SFT checkpoint improves preservation and reduces paired
substitution on held-out text, especially on the focused and multi-voice
probes—not merely on the training-like dev set.

The first comparison should be:

1. Base Qwen2.5-Omni-3B.
2. Qwen SFT on the 1,452 targeted multi-voice rows.

A follow-up ablation can compare the targeted-only condition with a deliberate
mixture of the legacy 1,000-row dataset.  Do not merge the legacy data into the
first run by default: it would make the causal result less clear.

## Data-generation status

All 1,716 targeted train/dev WAVs have been generated and validated.  The
three evaluation probes are also generated and have base-model predictions.
No additional synthetic audio is required before the first SFT run.  If errors
remain concentrated after SFT, construct a DPO preference pair from the same
audio (chosen: exact transcript; rejected: observed confusable transcript);
that does not require another Piper generation pass.
