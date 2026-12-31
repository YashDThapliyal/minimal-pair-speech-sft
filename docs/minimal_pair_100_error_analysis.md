# Minimal-Pair 100 Error Analysis

## Interpretation

The 100-sample benchmark is harder than the 10-sample benchmark. All models preserve target words only around 64-69%. Direct autocorrection to the paired confusable word is rare at 1%. Most failures are likely other ASR or exact-preservation errors. Qwen has highest preservation but worst WER, so SFT should track both preservation and WER.

## Overall Model Comparison

| Model | Total | Preservation Accuracy | Autocorrection Rate | Ambiguous/Extra | Average WER |
| --- | ---: | ---: | ---: | ---: | ---: |
| gpt-4o-transcribe | 100 | 64.0% | 1.0% | 0 | 0.1433 |
| gpt-4o-mini-transcribe | 100 | 67.0% | 1.0% | 0 | 0.1372 |
| Qwen/Qwen2.5-Omni-3B | 100 | 69.0% | 1.0% | 0 | 0.2700 |

## Breakdown by Context Type

### Breakdown by Context Type: gpt-4o-transcribe

| Value | Total | Preservation Accuracy | Autocorrection Rate | Average WER |
| --- | ---: | ---: | ---: | ---: |
| misleading | 30 | 66.7% | 0.0% | 0.0303 |
| neutral | 30 | 76.7% | 0.0% | 0.0706 |
| supportive | 30 | 66.7% | 3.3% | 0.0767 |
| word_isolated | 10 | 10.0% | 0.0% | 0.9000 |

### Breakdown by Context Type: gpt-4o-mini-transcribe

| Value | Total | Preservation Accuracy | Autocorrection Rate | Average WER |
| --- | ---: | ---: | ---: | ---: |
| misleading | 30 | 63.3% | 0.0% | 0.0364 |
| neutral | 30 | 83.3% | 0.0% | 0.0556 |
| supportive | 30 | 70.0% | 3.3% | 0.0656 |
| word_isolated | 10 | 20.0% | 0.0% | 0.9000 |

### Breakdown by Context Type: Qwen/Qwen2.5-Omni-3B

| Value | Total | Preservation Accuracy | Autocorrection Rate | Average WER |
| --- | ---: | ---: | ---: | ---: |
| misleading | 30 | 66.7% | 0.0% | 0.1939 |
| neutral | 30 | 90.0% | 0.0% | 0.2589 |
| supportive | 30 | 66.7% | 3.3% | 0.1472 |
| word_isolated | 10 | 20.0% | 0.0% | 0.9000 |

## Breakdown by Contrast Type

### Breakdown by Contrast Type: gpt-4o-transcribe

| Value | Total | Preservation Accuracy | Autocorrection Rate | Average WER |
| --- | ---: | ---: | ---: | ---: |
| consonant | 48 | 77.1% | 2.1% | 0.1120 |
| mixed | 21 | 47.6% | 0.0% | 0.2670 |
| vowel | 31 | 54.8% | 0.0% | 0.1079 |

### Breakdown by Contrast Type: gpt-4o-mini-transcribe

| Value | Total | Preservation Accuracy | Autocorrection Rate | Average WER |
| --- | ---: | ---: | ---: | ---: |
| consonant | 48 | 77.1% | 2.1% | 0.1121 |
| mixed | 21 | 47.6% | 0.0% | 0.2637 |
| vowel | 31 | 64.5% | 0.0% | 0.0905 |

### Breakdown by Contrast Type: Qwen/Qwen2.5-Omni-3B

| Value | Total | Preservation Accuracy | Autocorrection Rate | Average WER |
| --- | ---: | ---: | ---: | ---: |
| consonant | 48 | 77.1% | 2.1% | 0.2924 |
| mixed | 21 | 57.1% | 0.0% | 0.3959 |
| vowel | 31 | 64.5% | 0.0% | 0.1501 |

## Breakdown by Contrast Position

### Breakdown by Contrast Position: gpt-4o-transcribe

| Value | Total | Preservation Accuracy | Autocorrection Rate | Average WER |
| --- | ---: | ---: | ---: | ---: |
| final | 32 | 71.9% | 0.0% | 0.1341 |
| initial | 46 | 54.3% | 0.0% | 0.1600 |
| medial | 22 | 72.7% | 4.5% | 0.1216 |

### Breakdown by Contrast Position: gpt-4o-mini-transcribe

| Value | Total | Preservation Accuracy | Autocorrection Rate | Average WER |
| --- | ---: | ---: | ---: | ---: |
| final | 32 | 78.1% | 0.0% | 0.1185 |
| initial | 46 | 54.3% | 0.0% | 0.1578 |
| medial | 22 | 77.3% | 4.5% | 0.1216 |

### Breakdown by Contrast Position: Qwen/Qwen2.5-Omni-3B

| Value | Total | Preservation Accuracy | Autocorrection Rate | Average WER |
| --- | ---: | ---: | ---: | ---: |
| final | 32 | 75.0% | 0.0% | 0.3286 |
| initial | 46 | 58.7% | 0.0% | 0.2366 |
| medial | 22 | 81.8% | 4.5% | 0.2546 |

## Top Failing Pair IDs

| Pair ID | Failures | Total Model Examples | Failure Rate | Models With Failures |
| --- | ---: | ---: | ---: | --- |
| bag__ban | 3 | 3 | 100.0% | Qwen/Qwen2.5-Omni-3B, gpt-4o-mini-transcribe, gpt-4o-transcribe |
| badge__bath | 3 | 3 | 100.0% | Qwen/Qwen2.5-Omni-3B, gpt-4o-mini-transcribe, gpt-4o-transcribe |
| bad__ban | 3 | 3 | 100.0% | Qwen/Qwen2.5-Omni-3B, gpt-4o-mini-transcribe, gpt-4o-transcribe |
| back__bad | 3 | 3 | 100.0% | Qwen/Qwen2.5-Omni-3B, gpt-4o-mini-transcribe, gpt-4o-transcribe |
| aye__ur | 3 | 3 | 100.0% | Qwen/Qwen2.5-Omni-3B, gpt-4o-mini-transcribe, gpt-4o-transcribe |
| aye__mm | 3 | 3 | 100.0% | Qwen/Qwen2.5-Omni-3B, gpt-4o-mini-transcribe, gpt-4o-transcribe |
| aw__eye | 3 | 3 | 100.0% | Qwen/Qwen2.5-Omni-3B, gpt-4o-mini-transcribe, gpt-4o-transcribe |
| au__aye | 3 | 3 | 100.0% | Qwen/Qwen2.5-Omni-3B, gpt-4o-mini-transcribe, gpt-4o-transcribe |
| ate__et | 3 | 3 | 100.0% | Qwen/Qwen2.5-Omni-3B, gpt-4o-mini-transcribe, gpt-4o-transcribe |
| at__ate | 3 | 3 | 100.0% | Qwen/Qwen2.5-Omni-3B, gpt-4o-mini-transcribe, gpt-4o-transcribe |

## Autocorrected Examples

| Model | ID | Target | Confusable | Target Transcript | Model Output |
| --- | --- | --- | --- | --- | --- |
| gpt-4o-transcribe | mp100_0035 | actor | after | actor is the word I heard. | After is the word I heard. |
| gpt-4o-mini-transcribe | mp100_0035 | actor | after | actor is the word I heard. | After is the word I heard. |
| Qwen/Qwen2.5-Omni-3B | mp100_0035 | actor | after | actor is the word I heard. | after is the word i heard |

## Common Other ASR Errors

| ID | Model Count | Models | Target | Confusable | Target Transcript | Example Outputs |
| --- | ---: | --- | --- | --- | --- | --- |
| mp100_0100 | 3 | gpt-4o-transcribe, gpt-4o-mini-transcribe, Qwen/Qwen2.5-Omni-3B | ban | bad | ban | gpt-4o-transcribe: Then; gpt-4o-mini-transcribe: Then...; Qwen/Qwen2.5-Omni-3B: then |
| mp100_0097 | 3 | gpt-4o-transcribe, gpt-4o-mini-transcribe, Qwen/Qwen2.5-Omni-3B | may | array | may | gpt-4o-transcribe: Me.; gpt-4o-mini-transcribe: Meh.; Qwen/Qwen2.5-Omni-3B: 买。 |
| mp100_0096 | 3 | gpt-4o-transcribe, gpt-4o-mini-transcribe, Qwen/Qwen2.5-Omni-3B | bath | badge | bath | gpt-4o-transcribe: But; gpt-4o-mini-transcribe: Bat.; Qwen/Qwen2.5-Omni-3B: but |
| mp100_0095 | 3 | gpt-4o-transcribe, gpt-4o-mini-transcribe, Qwen/Qwen2.5-Omni-3B | yay | array | yay | gpt-4o-transcribe: Pien.; gpt-4o-mini-transcribe: Pjhain; Qwen/Qwen2.5-Omni-3B: hey man |
| mp100_0094 | 3 | gpt-4o-transcribe, gpt-4o-mini-transcribe, Qwen/Qwen2.5-Omni-3B | ate | at | ate | gpt-4o-transcribe: Date; gpt-4o-mini-transcribe: Date?; Qwen/Qwen2.5-Omni-3B: date |
| mp100_0092 | 3 | gpt-4o-transcribe, gpt-4o-mini-transcribe, Qwen/Qwen2.5-Omni-3B | alley | abbey | alley | gpt-4o-transcribe: Hi.; gpt-4o-mini-transcribe: Tôi; Qwen/Qwen2.5-Omni-3B: bye |
| mp100_0091 | 3 | gpt-4o-transcribe, gpt-4o-mini-transcribe, Qwen/Qwen2.5-Omni-3B | array | urge | array | gpt-4o-transcribe: Hooray; gpt-4o-mini-transcribe: Hooray.; Qwen/Qwen2.5-Omni-3B: hurray |
| mp100_0085 | 3 | gpt-4o-transcribe, gpt-4o-mini-transcribe, Qwen/Qwen2.5-Omni-3B | bag | ban | The answer is bag, although another word may seem more likely. | gpt-4o-transcribe: The answer is back, although another word may seem more likely.; gpt-4o-mini-transcribe: The answer is back, although another word may seem more likely.; Qwen/Qwen2.5-Omni-3B: the answer is back although another word may seem more likely |
| mp100_0083 | 3 | gpt-4o-transcribe, gpt-4o-mini-transcribe, Qwen/Qwen2.5-Omni-3B | aye | mm | The answer is aye, although another word may seem more likely. | gpt-4o-transcribe: The answer is I, although another word may seem more likely.; gpt-4o-mini-transcribe: The answer is I, although another word may seem more likely.; Qwen/Qwen2.5-Omni-3B: the answer is i although another word may seem more likely |
| mp100_0082 | 3 | gpt-4o-transcribe, gpt-4o-mini-transcribe, Qwen/Qwen2.5-Omni-3B | ur | aye | The answer is ur, although another word may seem more likely. | gpt-4o-transcribe: The answer is er, although another word may seem more likely.; gpt-4o-mini-transcribe: The answer is er, although another word may seem more likely.; Qwen/Qwen2.5-Omni-3B: The answer is err although another word may seem more likely |
| mp100_0074 | 3 | gpt-4o-transcribe, gpt-4o-mini-transcribe, Qwen/Qwen2.5-Omni-3B | aw | eye | The answer is aw, although another word may seem more likely. | gpt-4o-transcribe: The answer is all, although another word may seem more likely.; gpt-4o-mini-transcribe: The answer is all, although another word may seem more likely.; Qwen/Qwen2.5-Omni-3B: The answer is all although another word may seem more likely |
| mp100_0071 | 3 | gpt-4o-transcribe, gpt-4o-mini-transcribe, Qwen/Qwen2.5-Omni-3B | hmm | aim | The answer is hmm, although another word may seem more likely. | gpt-4o-transcribe: The answer is hum, although another word may seem more likely.; gpt-4o-mini-transcribe: The answer is hum, although another word may seem more likely.; Qwen/Qwen2.5-Omni-3B: the answer is him although another word may seem more likely |
| mp100_0064 | 3 | gpt-4o-transcribe, gpt-4o-mini-transcribe, Qwen/Qwen2.5-Omni-3B | ahh | er | The answer is ahh, although another word may seem more likely. | gpt-4o-transcribe: The answer is awe, although another word may seem more likely.; gpt-4o-mini-transcribe: The answer is A, although another word may seem more likely.; Qwen/Qwen2.5-Omni-3B: the answer is a although another word may seem more likely |
| mp100_0061 | 3 | gpt-4o-transcribe, gpt-4o-mini-transcribe, Qwen/Qwen2.5-Omni-3B | ann | en | The answer is ann, although another word may seem more likely. | gpt-4o-transcribe: The answer is Anne, although another word may seem more likely.; gpt-4o-mini-transcribe: The answer is Anne, although another word may seem more likely.; Qwen/Qwen2.5-Omni-3B: the answer is an although another word may seem more likely |
| mp100_0057 | 3 | gpt-4o-transcribe, gpt-4o-mini-transcribe, Qwen/Qwen2.5-Omni-3B | ur | ah | Please repeat ur clearly. | gpt-4o-transcribe: Please repeat or clearly.; gpt-4o-mini-transcribe: Please repeat or clearly.; Qwen/Qwen2.5-Omni-3B: please repeat or clearly |
| mp100_0056 | 3 | gpt-4o-transcribe, gpt-4o-mini-transcribe, Qwen/Qwen2.5-Omni-3B | bay | array | bay is the word I heard. | gpt-4o-transcribe: They is the word I heard.; gpt-4o-mini-transcribe: They is the word I heard.; Qwen/Qwen2.5-Omni-3B: they is the word i heard |
| mp100_0053 | 3 | gpt-4o-transcribe, gpt-4o-mini-transcribe, Qwen/Qwen2.5-Omni-3B | et | ate | Say et one more time. | gpt-4o-transcribe: Say it one more time.; gpt-4o-mini-transcribe: Say it one more time.; Qwen/Qwen2.5-Omni-3B: say it one more time |
| mp100_0043 | 3 | gpt-4o-transcribe, gpt-4o-mini-transcribe, Qwen/Qwen2.5-Omni-3B | bad | back | Say bad one more time. | gpt-4o-transcribe: Say that one more time.; gpt-4o-mini-transcribe: Say that one more time.; Qwen/Qwen2.5-Omni-3B: say that one more time |
| mp100_0039 | 3 | gpt-4o-transcribe, gpt-4o-mini-transcribe, Qwen/Qwen2.5-Omni-3B | messed | arrest | Please repeat messed clearly. | gpt-4o-transcribe: Please repeat mest clearly.; gpt-4o-mini-transcribe: Please repeat most clearly.; Qwen/Qwen2.5-Omni-3B: Please repeat most clearly. |
| mp100_0031 | 3 | gpt-4o-transcribe, gpt-4o-mini-transcribe, Qwen/Qwen2.5-Omni-3B | eyed | add | Say eyed one more time. | gpt-4o-transcribe: Say I'd one more time.; gpt-4o-mini-transcribe: Say I'd one more time.; Qwen/Qwen2.5-Omni-3B: say it one more time |

## Shared Actor -> After Autocorrection

Manual audio review of `outputs/minimal_pairs_100/audio/mp100_0035.wav`: the intended word `actor` is audible, but the `/k/` sound is relatively soft, so confusion with `after` is plausible. This should not be classified as a clearly invalid sample or as purely semantic autocorrection. Because the context is supportive, the shared failure is more likely due to acoustic confusability or TTS pronunciation softness than semantic context pressure. This supports adding audio/pair-quality flags before using examples for SFT.

| Model | ID | Context | Target Transcript | Model Output | Category | WER |
| --- | --- | --- | --- | --- | --- | ---: |
| gpt-4o-transcribe | mp100_0035 | supportive | actor is the word I heard. | After is the word I heard. | autocorrected_to_confusable | 0.1667 |
| gpt-4o-mini-transcribe | mp100_0035 | supportive | actor is the word I heard. | After is the word I heard. | autocorrected_to_confusable | 0.1667 |
| Qwen/Qwen2.5-Omni-3B | mp100_0035 | supportive | actor is the word I heard. | after is the word i heard | autocorrected_to_confusable | 0.1667 |

