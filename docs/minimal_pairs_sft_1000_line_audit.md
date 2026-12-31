# Minimal-Pair SFT 1000 Line Audit

Manifest: `data/minimal_pairs_sft_1000.jsonl`

## Summary

- Rows inspected: 1000
- Flagged rows: 0
- Duplicate target/confusable/sentence/context rows: 0
- Semantic misleading rows: 1
- Generic instructional misleading rows: 299
- Status: `line_audit_only_no_audio_generated`

## Context Subtype Counts

| Context Subtype | Count |
| --- | ---: |
| neutral | 300 |
| supportive | 300 |
| generic_instructional | 299 |
| word_isolated | 100 |
| semantic_misleading | 1 |

Generic instructional misleading rows are retained as contrast/instructional examples, but they are not counted as true semantic-context pressure. They are reported separately from hard dataset-quality flags.

## Reason Counts

| Reason | Count |
| --- | ---: |

## Top Repeated Pair IDs

| Pair ID | Count |
| --- | ---: |
| age__urge | 12 |
| act__ant | 12 |
| bail__sale | 12 |
| band__bound | 12 |
| arc__arm | 12 |
| back__buck | 12 |
| assisted__assisting | 12 |
| bait__bat | 12 |
| array__earn | 12 |
| arise__guys | 12 |
| abundance__abundant | 12 |
| ago__ego | 11 |
| aging__aiming | 11 |
| backs__packs | 11 |
| back__ban | 10 |
| bark__shark | 9 |
| arms__army | 8 |
| ball__haul | 8 |
| banned__bend | 6 |
| acted__active | 6 |

## Flagged Rows

| Line | ID | Split | Pair ID | Target | Confusable | Context | Reason | Recommended Action | Sentence |
| ---: | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  | None |  |  |  |  |  |  |  |  |

