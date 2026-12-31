# Minimal-Pair 100 Error Analysis

## Interpretation

The 100-sample benchmark is harder than the 10-sample benchmark. All models preserve target words only around 64-69%. Direct autocorrection to the paired confusable word is rare at 1%. Most failures are likely other ASR or exact-preservation errors. Qwen has highest preservation but worst WER, so SFT should track both preservation and WER.

## Overall Model Comparison

| Model | Total | Preservation Accuracy | Autocorrection Rate | Ambiguous/Extra | Average WER |
| --- | ---: | ---: | ---: | ---: | ---: |
| qwen2_5_omni_3b_mps_terminal_scored | 288 | 72.2% | 11.5% | 0 | 0.2769 |

## Breakdown by Context Type

### Breakdown by Context Type: qwen2_5_omni_3b_mps_terminal_scored

| Value | Total | Preservation Accuracy | Autocorrection Rate | Average WER |
| --- | ---: | ---: | ---: | ---: |
| misleading | 144 | 77.8% | 17.4% | 0.0454 |
| neutral | 48 | 85.4% | 6.2% | 0.6042 |
| supportive | 48 | 91.7% | 4.2% | 0.1292 |
| word_isolated | 48 | 22.9% | 6.2% | 0.7917 |

## Breakdown by Contrast Type

### Breakdown by Contrast Type: qwen2_5_omni_3b_mps_terminal_scored

| Value | Total | Preservation Accuracy | Autocorrection Rate | Average WER |
| --- | ---: | ---: | ---: | ---: |
| consonant | 240 | 73.3% | 10.8% | 0.2681 |
| vowel | 48 | 66.7% | 14.6% | 0.3205 |

## Breakdown by Contrast Position

### Breakdown by Contrast Position: qwen2_5_omni_3b_mps_terminal_scored

| Value | Total | Preservation Accuracy | Autocorrection Rate | Average WER |
| --- | ---: | ---: | ---: | ---: |
| final | 72 | 56.9% | 27.8% | 0.3274 |
| initial | 144 | 80.6% | 4.2% | 0.2409 |
| medial | 72 | 70.8% | 9.7% | 0.2982 |

## Top Failing Pair IDs

| Pair ID | Failures | Total Model Examples | Failure Rate | Models With Failures |
| --- | ---: | ---: | ---: | --- |
| leaf__leave | 10 | 12 | 83.3% | qwen2_5_omni_3b_mps_terminal_scored |
| pool__pull | 7 | 12 | 58.3% | qwen2_5_omni_3b_mps_terminal_scored |
| cab__cap | 7 | 12 | 58.3% | qwen2_5_omni_3b_mps_terminal_scored |
| rice__rise | 6 | 12 | 50.0% | qwen2_5_omni_3b_mps_terminal_scored |
| thin__tin | 5 | 12 | 41.7% | qwen2_5_omni_3b_mps_terminal_scored |
| pen__pin | 5 | 12 | 41.7% | qwen2_5_omni_3b_mps_terminal_scored |
| bin__pin | 4 | 12 | 33.3% | qwen2_5_omni_3b_mps_terminal_scored |
| seat__seed | 3 | 12 | 25.0% | qwen2_5_omni_3b_mps_terminal_scored |
| glow__grow | 3 | 12 | 25.0% | qwen2_5_omni_3b_mps_terminal_scored |
| fan__van | 3 | 12 | 25.0% | qwen2_5_omni_3b_mps_terminal_scored |

## Autocorrected Examples

| Model | ID | Target | Confusable | Target Transcript | Model Output |
| --- | --- | --- | --- | --- | --- |
| qwen2_5_omni_3b_mps_terminal_scored | probe_0002 | tree | three | Tree people came early. | three people came early |
| qwen2_5_omni_3b_mps_terminal_scored | probe_0006 | tree | three | tree | three |
| qwen2_5_omni_3b_mps_terminal_scored | probe_0018 | tin | thin | tin | thin |
| qwen2_5_omni_3b_mps_terminal_scored | probe_0057 | pat | bat | He swung the pat at the pitch. | he swung the bat at the pitch |
| qwen2_5_omni_3b_mps_terminal_scored | probe_0070 | van | fan | Please write van. | fan |
| qwen2_5_omni_3b_mps_terminal_scored | probe_0135 | lock | rock | He skipped a lock across the lake. | he skipped a rock across the lake |
| qwen2_5_omni_3b_mps_terminal_scored | probe_0157 | pool | pull | Please pool the rope tighter. | pull the rope tighter |
| qwen2_5_omni_3b_mps_terminal_scored | probe_0161 | pool | pull | The speaker said pool clearly. | the speaker said pull clearly |
| qwen2_5_omni_3b_mps_terminal_scored | probe_0164 | pull | pool | They swam in the pull all day. | they swam in the pool all day |
| qwen2_5_omni_3b_mps_terminal_scored | probe_0165 | pull | pool | The pull had a diving board. | the pool had a diving board |
| qwen2_5_omni_3b_mps_terminal_scored | probe_0187 | pin | pen | Write with a pin on paper. | write with a pen on paper |
| qwen2_5_omni_3b_mps_terminal_scored | probe_0188 | pin | pen | She put the cap on the pin. | she put the cap on the pen |
| qwen2_5_omni_3b_mps_terminal_scored | probe_0189 | pin | pen | The pin leaked blue ink. | the pen leaked blue ink |
| qwen2_5_omni_3b_mps_terminal_scored | probe_0218 | cap | cab | We hailed a cap in the rain. | we hailed a cab in the rain |
| qwen2_5_omni_3b_mps_terminal_scored | probe_0223 | cab | cap | Wear a cab in the sun. | wear a cap in the sun |
| qwen2_5_omni_3b_mps_terminal_scored | probe_0224 | cab | cap | The cab covered his head. | the cap covered his head |
| qwen2_5_omni_3b_mps_terminal_scored | probe_0225 | cab | cap | His cab had a broad brim. | his cap had a broad brim |
| qwen2_5_omni_3b_mps_terminal_scored | probe_0226 | cab | cap | Please write cab. | cap |
| qwen2_5_omni_3b_mps_terminal_scored | probe_0229 | rice | rise | The sun will rice at six. | The sun will rise at six. |
| qwen2_5_omni_3b_mps_terminal_scored | probe_0230 | rice | rise | Prices rice quickly in summer. | prices rise quickly in summer |
| qwen2_5_omni_3b_mps_terminal_scored | probe_0235 | rise | rice | She served rise with dinner. | she served rice with dinner |
| qwen2_5_omni_3b_mps_terminal_scored | probe_0237 | rise | rice | We ordered a bowl of rise. | we ordered a bowl of rice |
| qwen2_5_omni_3b_mps_terminal_scored | probe_0241 | leaf | leave | Please leaf now. | please leave now |
| qwen2_5_omni_3b_mps_terminal_scored | probe_0242 | leaf | leave | We leaf after lunch. | we leave after lunch |
| qwen2_5_omni_3b_mps_terminal_scored | probe_0243 | leaf | leave | They leaf for the airport at dawn. | they leave for the airport at dawn |
| qwen2_5_omni_3b_mps_terminal_scored | probe_0244 | leaf | leave | Please write leaf. | leave |
| qwen2_5_omni_3b_mps_terminal_scored | probe_0245 | leaf | leave | The speaker said leaf clearly. | the speaker said leave clearly |
| qwen2_5_omni_3b_mps_terminal_scored | probe_0246 | leaf | leave | leaf | leave |
| qwen2_5_omni_3b_mps_terminal_scored | probe_0247 | leave | leaf | A leave fell from the branch. | a leaf fell from the branch |
| qwen2_5_omni_3b_mps_terminal_scored | probe_0248 | leave | leaf | The leave turned red in autumn. | the leaf turned red in autumn |
| qwen2_5_omni_3b_mps_terminal_scored | probe_0249 | leave | leaf | Each leave has thin veins. | each leaf has thin veins |
| qwen2_5_omni_3b_mps_terminal_scored | probe_0253 | bet | bed | She slept in a bet. | she slept in a bed |
| qwen2_5_omni_3b_mps_terminal_scored | probe_0259 | bed | bet | I bed ten dollars on it. | I bet ten dollars on it. |

## Common Other ASR Errors

| ID | Model Count | Models | Target | Confusable | Target Transcript | Example Outputs |
| --- | ---: | --- | --- | --- | --- | --- |
| probe_0288 | 1 | qwen2_5_omni_3b_mps_terminal_scored | both | boat | both | qwen2_5_omni_3b_mps_terminal_scored: bath |
| probe_0282 | 1 | qwen2_5_omni_3b_mps_terminal_scored | boat | both | boat | qwen2_5_omni_3b_mps_terminal_scored: but |
| probe_0276 | 1 | qwen2_5_omni_3b_mps_terminal_scored | seed | seat | seed | qwen2_5_omni_3b_mps_terminal_scored: seen |
| probe_0271 | 1 | qwen2_5_omni_3b_mps_terminal_scored | seed | seat | Please seed by the window. | qwen2_5_omni_3b_mps_terminal_scored: Please see by the window. |
| probe_0270 | 1 | qwen2_5_omni_3b_mps_terminal_scored | seat | seed | seat | qwen2_5_omni_3b_mps_terminal_scored: shade |
| probe_0258 | 1 | qwen2_5_omni_3b_mps_terminal_scored | bet | bed | bet | qwen2_5_omni_3b_mps_terminal_scored: bad |
| probe_0252 | 1 | qwen2_5_omni_3b_mps_terminal_scored | leave | leaf | leave | qwen2_5_omni_3b_mps_terminal_scored: live |
| probe_0240 | 1 | qwen2_5_omni_3b_mps_terminal_scored | rise | rice | rise | qwen2_5_omni_3b_mps_terminal_scored: wise |
| probe_0234 | 1 | qwen2_5_omni_3b_mps_terminal_scored | rice | rise | rice | qwen2_5_omni_3b_mps_terminal_scored: Mice. |
| probe_0228 | 1 | qwen2_5_omni_3b_mps_terminal_scored | cab | cap | cab | qwen2_5_omni_3b_mps_terminal_scored: tap |
| probe_0222 | 1 | qwen2_5_omni_3b_mps_terminal_scored | cap | cab | cap | qwen2_5_omni_3b_mps_terminal_scored: tap |
| probe_0216 | 1 | qwen2_5_omni_3b_mps_terminal_scored | grow | glow | grow | qwen2_5_omni_3b_mps_terminal_scored: bell |
| probe_0213 | 1 | qwen2_5_omni_3b_mps_terminal_scored | grow | glow | The fire grew brightly at night. | qwen2_5_omni_3b_mps_terminal_scored: the fire grew brightly at night |
| probe_0210 | 1 | qwen2_5_omni_3b_mps_terminal_scored | glow | grow | glow | qwen2_5_omni_3b_mps_terminal_scored: the law |
| probe_0201 | 1 | qwen2_5_omni_3b_mps_terminal_scored | pray | play | They watched a pray at noon. | qwen2_5_omni_3b_mps_terminal_scored: they watched a prey at noon |
| probe_0193 | 1 | qwen2_5_omni_3b_mps_terminal_scored | play | pray | They play before dinner. | qwen2_5_omni_3b_mps_terminal_scored: they played before dinner |
| probe_0192 | 1 | qwen2_5_omni_3b_mps_terminal_scored | pin | pen | pin | qwen2_5_omni_3b_mps_terminal_scored: thing |
| probe_0186 | 1 | qwen2_5_omni_3b_mps_terminal_scored | pen | pin | pen | qwen2_5_omni_3b_mps_terminal_scored: ten |
| probe_0180 | 1 | qwen2_5_omni_3b_mps_terminal_scored | beat | bit | beat | qwen2_5_omni_3b_mps_terminal_scored: date |
| probe_0174 | 1 | qwen2_5_omni_3b_mps_terminal_scored | bit | beat | bit | qwen2_5_omni_3b_mps_terminal_scored: bed |

## Shared Actor -> After Autocorrection

Manual audio review of `outputs/minimal_pairs_100/audio/mp100_0035.wav`: the intended word `actor` is audible, but the `/k/` sound is relatively soft, so confusion with `after` is plausible. This should not be classified as a clearly invalid sample or as purely semantic autocorrection. Because the context is supportive, the shared failure is more likely due to acoustic confusability or TTS pronunciation softness than semantic context pressure. This supports adding audio/pair-quality flags before using examples for SFT.

| Model | ID | Context | Target Transcript | Model Output | Category | WER |
| --- | --- | --- | --- | --- | --- | ---: |
| Not found |  |  |  |  |  |  |
