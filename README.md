# minimal-pair-speech-sft

Speech models sometimes write the word that makes sense instead of the word that was said. Play one a clip of "I got tree apples" and it may hand back "I got three apples."

This repo is an experiment on that habit: can you fine-tune it out of a model? I built synthetic speech where I know exactly which word is in every clip, used it to find where [Qwen2.5-Omni-3B](https://huggingface.co/Qwen/Qwen2.5-Omni-3B) swaps words, and fine-tuned it on those cases.

The full write-up is on my site: **[I Got Tree Apples](https://yashdthapliyal.com/blog/tree-apples.html)**.

## What happened

- In sentences built to pull it toward the wrong word, base Qwen kept the spoken word in 76 of 132 clips.
- After fine-tuning on 54 minutes of targeted synthetic speech, it kept 116 of 132, in sentences it never trained on.
- It did not start preferring odd words. Where the spoken word was the sensible one, it kept 64 of 66, up from 60.
- The 13 word pairs I left out of training, which base Qwen never swapped, did not change.

## The pipeline

```text
minimal pair  ->  sentence  ->  Piper text-to-speech  ->  audio clip  ->  Qwen  ->  transcript  ->  scorer
(tree/three)      "I got tree apples."   3 voices                                              kept or swapped?
```

1. **Find word pairs.** Search the CMU pronouncing dictionary for common words one sound apart (tree/three, rice/rise, pen/pin), then filter out homophones, accent-dependent pairs, names and very short words.
2. **Write sentences.** Each pair gets sentences that pull toward the other word ("I got tree apples"), sentences that agree with the spoken word, neutral carrier phrases, and the word alone.
3. **Synthesize.** [Piper](https://github.com/rhasspy/piper) reads every sentence. The pipeline logs the phoneme sequence Piper was given and checks each WAV, so the label on a clip is the word that is actually in it.
4. **Probe.** Run the base model on a 24-pair probe and see which pairs it swaps. It swapped 11 of them.
5. **Fine-tune.** New sentences for those 11 pairs, read by three Piper voices: 1,452 training clips and 264 development clips. A LoRA adapter on Qwen's "thinker" (the half that hears audio and writes text), 3 epochs on one A100.
6. **Score.** For each transcript: did it keep the spoken word, or swap in the other word of the pair? The model never sees which word is the target.

## What's in here

| Path | What it is |
| --- | --- |
| `synthetic_phoneme_pipeline/` | The synthesis package: text in, Piper audio and phoneme labels out |
| `scripts/` | Builders for the sentence lists, the Qwen and OpenAI baselines, the fine-tuning harness, and the scorer |
| `data/` | The sentence lists (manifests) for every set, plus their validation reports |
| `configs/` | Training configs, including the one used for the reported run |
| `notebooks/` | The Colab notebook the reported run was trained in |
| `results/targeted_sft_v1/` | Scored transcripts and summaries for the base and fine-tuned model on all four test sets |
| `docs/` | Notes from each stage, and the full command reference in `docs/pipeline_reference.md` |
| `tests/` | Unit tests for the builders, filters, formatter and scorer |

The audio is not in the repo. Every clip can be regenerated from the sentence lists in `data/` with the scripts here. The trained adapter weights are not included either.

## Running it

```bash
pip install -r requirements.txt
brew install espeak-ng   # or your platform's package; Piper needs it
```

Then follow `docs/pipeline_reference.md`, which has the commands for each step: generating clips, running the baselines, building the fine-tuning set, training, and scoring. If you only want to check the numbers, everything in the write-up can be recomputed from the JSONL files in `results/targeted_sft_v1/`.

## Good to know

- All of the audio is synthetic, from three Piper voices. Nothing here has been tested on human recordings.
- Piper voices come with their own licenses. Check the license of any voice before you reuse audio generated from it.
- This is one training run on one model.

## License

MIT. See `LICENSE`.

## Thanks

Thanks to the Berkeley Speech Group, Chenxu Guo and Jiachen Lian for their guidance.
