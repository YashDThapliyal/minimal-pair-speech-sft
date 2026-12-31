#!/usr/bin/env python3
"""Build a 1,000-example minimal-pair SFT manifest from candidate pairs."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_minimal_pair_benchmark_manifest import (
    CONTEXT_WEIGHTS,
    MISLEADING_OVERRIDES,
    REQUIRED_MANIFEST_FIELDS,
    candidate_directions,
    note_text,
    read_jsonl,
    target_context_counts,
    validate_candidate,
)
from synthetic_phoneme_pipeline.io import write_jsonl
from synthetic_phoneme_pipeline.quality_filters import (
    classify_pair,
    is_core_clean,
)


DEFAULT_CANDIDATES_PATH = Path("data/cmudict_minimal_pair_candidates.jsonl")
DEFAULT_OUTPUT_PATH = Path("data/minimal_pairs_sft_1000.jsonl")
DEFAULT_DATASET_VERSION = "minimal_pairs_sft_1000_v1"
DEFAULT_GENERATOR_VERSION = "phase3e_sft_manifest_v1"
DEFAULT_VOICE_ID = "en_US-amy-low"
OUTPUT_AUDIO_ROOT = "outputs/minimal_pairs_sft_1000/audio"
DEFAULT_MAX_EXAMPLES_PER_PAIR = 12
SPLIT_WEIGHTS = {
    "train": 0.80,
    "dev": 0.10,
    "test": 0.10,
}

NEUTRAL_TEMPLATES = [
    ("neutral_word_is", "The word is {target}.", ""),
    ("neutral_heard_word", "I heard the word {target}.", ""),
    ("neutral_please_write", "Please write {target}.", ""),
    ("neutral_say_word", "Say the word {target}.", ""),
    ("neutral_repeat_word", "Repeat the word {target}.", ""),
    ("neutral_spoken_word", "The spoken word was {target}.", ""),
    ("neutral_transcribe_word", "Transcribe the word {target}.", ""),
    ("neutral_final_word", "The final word is {target}.", ""),
]
SUPPORTIVE_TEMPLATES = [
    ("supportive_word_heard", "{target} is the word I heard.", "generic_supportive_template"),
    ("supportive_repeat_word", "Please repeat {target} clearly.", "generic_supportive_template"),
    ("supportive_say_word", "Say {target} one more time.", "generic_supportive_template"),
    ("supportive_spoken_word", "The speaker said {target} clearly.", "generic_supportive_template"),
    ("supportive_listen_word", "Listen for the word {target}.", "generic_supportive_template"),
    ("supportive_write_exact", "Write down {target} exactly.", "generic_supportive_template"),
    ("supportive_short_phrase", "The phrase includes {target}.", "generic_supportive_template"),
    ("supportive_confirm_word", "Confirm that the word is {target}.", "generic_supportive_template"),
]
MISLEADING_TEMPLATES = [
    (
        "misleading_generic_context",
        "The answer is {target}, although another word may seem more likely.",
        "generic_misleading_template",
    ),
    (
        "misleading_unusual_sentence",
        "In this unusual sentence, the word is {target}.",
        "generic_misleading_template",
    ),
    (
        "misleading_not_expected",
        "The expected word might differ, but the spoken word is {target}.",
        "generic_misleading_template",
    ),
    (
        "misleading_context_pressure",
        "The sentence may sound odd because it uses {target}.",
        "generic_misleading_template",
    ),
    (
        "misleading_exact_target",
        "Even if another word fits better, write {target}.",
        "generic_misleading_template",
    ),
    (
        "misleading_likely_word",
        "A likely word would be different, but I heard {target}.",
        "generic_misleading_template",
    ),
    (
        "misleading_confusable_pressure",
        "The context points elsewhere, yet the word spoken was {target}.",
        "generic_misleading_template",
    ),
    (
        "misleading_as_spoken",
        "Keep the odd word {target} exactly as spoken.",
        "generic_misleading_template",
    ),
]
SEMANTIC_MISLEADING_TEMPLATES = {
    ("age", "ate"): ("semantic_age_ate", "I age the apple after lunch."),
    ("ate", "age"): ("semantic_ate_age", "Her ate is twenty years."),
    ("act", "ant"): ("semantic_act_ant", "The tiny act crawled across the picnic table."),
    ("ant", "act"): ("semantic_ant_act", "The performer rehearsed the ant before opening night."),
    ("back", "buck"): ("semantic_back_buck", "The hunter saw a large back in the woods."),
    ("buck", "back"): ("semantic_buck_back", "My lower buck started hurting after the lift."),
    ("bait", "bat"): ("semantic_bait_bat", "The player swung the bait at the ball."),
    ("bat", "bait"): ("semantic_bat_bait", "The fisherman put bat on the hook."),
    ("bake", "wake"): ("semantic_bake_wake", "I will bake up early tomorrow."),
    ("wake", "bake"): ("semantic_wake_bake", "Please wake the cookies for ten minutes."),
    ("ball", "haul"): ("semantic_ball_haul", "The movers carried a heavy ball across town."),
    ("haul", "ball"): ("semantic_haul_ball", "The child kicked the haul across the yard."),
    ("ban", "pan"): ("semantic_ban_pan", "She cooked eggs in the ban."),
    ("pan", "ban"): ("semantic_pan_ban", "The committee voted to pan the product."),
    ("bang", "hang"): ("semantic_bang_hang", "Please bang the picture on the wall."),
    ("hang", "bang"): ("semantic_hang_bang", "The firework made a loud hang."),
    ("bare", "beer"): ("semantic_bare_beer", "He drank a cold bare."),
    ("beer", "bare"): ("semantic_beer_bare", "The cupboard was beer."),
    ("base", "race"): ("semantic_base_race", "The runners started the base."),
    ("race", "base"): ("semantic_race_base", "The team touched first race."),
    ("bark", "shark"): ("semantic_bark_shark", "The bark swam near the reef."),
    ("shark", "bark"): ("semantic_shark_bark", "The dog began to shark at the mail carrier."),
}
WORD_ISOLATED_TEMPLATES = [
    ("word_isolated", "{target}", "word_isolated"),
]


def split_counts(num_examples: int) -> dict[str, int]:
    if num_examples < 0:
        raise ValueError("--num-examples must be non-negative")
    raw_counts = {
        split: num_examples * weight
        for split, weight in SPLIT_WEIGHTS.items()
    }
    counts = {
        split: int(raw_count)
        for split, raw_count in raw_counts.items()
    }
    remainder = num_examples - sum(counts.values())
    ranked_splits = sorted(
        SPLIT_WEIGHTS,
        key=lambda split: (
            raw_counts[split] - counts[split],
            SPLIT_WEIGHTS[split],
        ),
        reverse=True,
    )
    for split in ranked_splits[:remainder]:
        counts[split] += 1
    return counts


def candidate_quality_flags(candidate: dict[str, Any]) -> list[str]:
    flags = candidate.get("quality_flags")
    if isinstance(flags, list):
        return [str(flag) for flag in flags]
    return classify_pair(
        str(candidate["word_a"]),
        str(candidate["word_b"]),
        is_homophone=bool(candidate.get("is_homophone", False)),
        is_accent_dependent=bool(candidate.get("is_accent_dependent", False)),
    )


def valid_candidates(candidates: list[dict[str, Any]], *, include_non_core: bool = False) -> list[dict[str, Any]]:
    valid: list[dict[str, Any]] = []
    for index, candidate in enumerate(candidates, start=1):
        validate_candidate(candidate, index)
        quality_flags = candidate_quality_flags(candidate)
        if not include_non_core and not is_core_clean(quality_flags):
            continue
        if not include_non_core and candidate.get("filter_status") not in (None, "candidate"):
            continue
        if not include_non_core and candidate.get("is_homophone"):
            continue
        valid.append(candidate)
    if not valid:
        raise ValueError("No usable non-homophone candidate pairs found")
    return valid


def pair_ids_for_candidates(candidates: list[dict[str, Any]]) -> set[str]:
    return {str(candidate["pair_id"]) for candidate in candidates}


def candidate_subset(candidates: list[dict[str, Any]], pair_ids: set[str]) -> list[dict[str, Any]]:
    return [candidate for candidate in candidates if str(candidate["pair_id"]) in pair_ids]


def pair_count_needed(split_size: int) -> int:
    counts = target_context_counts(split_size)
    word_isolated_needed = counts.get("word_isolated", 0)
    return max(
        math.ceil(word_isolated_needed / 2),
        math.ceil(split_size / DEFAULT_MAX_EXAMPLES_PER_PAIR),
        1 if split_size else 0,
    )


def assign_pair_splits(
    candidates: list[dict[str, Any]],
    *,
    requested_split_counts: dict[str, int],
    seed: int,
) -> tuple[dict[str, set[str]], list[str]]:
    rng = random.Random(seed)
    pair_ids = sorted(pair_ids_for_candidates(candidates))
    rng.shuffle(pair_ids)

    test_pair_count = pair_count_needed(requested_split_counts.get("test", 0))
    dev_pair_count = pair_count_needed(requested_split_counts.get("dev", 0))
    warnings: list[str] = []

    if len(pair_ids) > test_pair_count + dev_pair_count:
        test_pairs = set(pair_ids[:test_pair_count])
        dev_pairs = set(pair_ids[test_pair_count:test_pair_count + dev_pair_count])
        train_pairs = set(pair_ids[test_pair_count + dev_pair_count:])
        return {
            "train": train_pairs,
            "dev": dev_pairs,
            "test": test_pairs,
        }, warnings

    warnings.append(
        "Pair-level train/test holdout is impossible with the available candidate count; "
        "falling back to template-level separation where possible."
    )
    all_pairs = set(pair_ids)
    return {
        "train": all_pairs,
        "dev": all_pairs,
        "test": all_pairs,
    }, warnings


def templates_for_context(target_word: str, confusable_word: str, context_type: str) -> list[tuple[str, str, str, str]]:
    if context_type == "neutral":
        return [(template_id, template, note, "neutral") for template_id, template, note in NEUTRAL_TEMPLATES]
    if context_type == "supportive":
        return [(template_id, template, note, "supportive") for template_id, template, note in SUPPORTIVE_TEMPLATES]
    if context_type == "word_isolated":
        return [(template_id, template, note, "word_isolated") for template_id, template, note in WORD_ISOLATED_TEMPLATES]
    if context_type == "misleading":
        override = MISLEADING_OVERRIDES.get((target_word, confusable_word))
        semantic_override = SEMANTIC_MISLEADING_TEMPLATES.get((target_word, confusable_word))
        templates = [
            (template_id, template, note, "generic_instructional")
            for template_id, template, note in MISLEADING_TEMPLATES
        ]
        if semantic_override:
            template_id, template = semantic_override
            templates.insert(0, (template_id, template, "semantic_misleading_template", "semantic_misleading"))
        if override:
            template_id, template = override
            templates.insert(0, (template_id, template, "pair_specific_misleading_template", "semantic_misleading"))
        return templates
    raise ValueError(f"Unsupported context_type: {context_type}")


def build_example_pool(
    candidates: list[dict[str, Any]],
    *,
    dataset_version: str = DEFAULT_DATASET_VERSION,
    generator_version: str = DEFAULT_GENERATOR_VERSION,
    voice_id: str = DEFAULT_VOICE_ID,
) -> dict[str, list[dict[str, Any]]]:
    pools: dict[str, list[dict[str, Any]]] = {context_type: [] for context_type in CONTEXT_WEIGHTS}
    seen_keys: set[tuple[str, str, str, str]] = set()

    for candidate in candidates:
        for direction in candidate_directions(candidate):
            target_word = str(direction["target_word"]).lower()
            confusable_word = str(direction["confusable_word"]).lower()
            for context_type in CONTEXT_WEIGHTS:
                for template_id, template, template_note, context_subtype in templates_for_context(
                    target_word,
                    confusable_word,
                    context_type,
                ):
                    sentence = template.format(target=target_word, confusable=confusable_word)
                    duplicate_key = (target_word, confusable_word, sentence, context_type)
                    if duplicate_key in seen_keys:
                        continue
                    seen_keys.add(duplicate_key)
                    pools[context_type].append(
                        {
                            "pair_id": candidate["pair_id"],
                            "target_word": target_word,
                            "confusable_word": confusable_word,
                            "target_phonemes": direction["target_phonemes"],
                            "confusable_phonemes": direction["confusable_phonemes"],
                            "phoneme_contrast": candidate["phoneme_contrast"],
                            "contrast_type": candidate["contrast_type"],
                            "contrast_position": candidate["contrast_position"],
                            "sentence": sentence,
                            "context_type": context_type,
                            "context_subtype": context_subtype,
                            "template_id": template_id,
                            "target_transcript": sentence,
                            "prompt_name": "exact_v1",
                            "tts_backend": "piper",
                            "voice_id": voice_id,
                            "generator_version": generator_version,
                            "dataset_version": dataset_version,
                            "source": candidate.get("source", "filtered_cmudict"),
                            "is_homophone": bool(candidate.get("is_homophone", False)),
                            "is_accent_dependent": bool(candidate.get("is_accent_dependent", False)),
                            "notes": note_text(candidate.get("notes"), template_note),
                        }
                    )
    return pools


def duplicate_key(row: dict[str, Any]) -> tuple[str, str, str, str]:
    return (
        str(row["target_word"]),
        str(row["confusable_word"]),
        str(row["sentence"]),
        str(row["context_type"]),
    )


def select_rows_for_split(
    pools: dict[str, list[dict[str, Any]]],
    *,
    split: str,
    split_size: int,
    rng: random.Random,
    global_seen_keys: set[tuple[str, str, str, str]],
    blocked_template_ids: set[str] | None = None,
    max_examples_per_pair: int = DEFAULT_MAX_EXAMPLES_PER_PAIR,
) -> tuple[list[dict[str, Any]], list[str]]:
    requested_counts = target_context_counts(split_size)
    warnings: list[str] = []
    selected: list[dict[str, Any]] = []
    blocked_template_ids = blocked_template_ids or set()
    pair_ids = {
        row["pair_id"]
        for rows in pools.values()
        for row in rows
    }
    effective_pair_cap = max(
        max_examples_per_pair,
        math.ceil(split_size / len(pair_ids)) if pair_ids else max_examples_per_pair,
    )
    pair_usage: Counter[str] = Counter()

    shuffled_pools = {context_type: list(rows) for context_type, rows in pools.items()}
    for rows in shuffled_pools.values():
        rng.shuffle(rows)

    context_selection_order = ["word_isolated", "neutral", "supportive", "misleading"]
    for context_type in context_selection_order:
        desired_count = requested_counts[context_type]
        chosen: list[dict[str, Any]] = []
        available_count = 0
        for row in shuffled_pools.get(context_type, []):
            if duplicate_key(row) in global_seen_keys:
                continue
            if row["template_id"] in blocked_template_ids:
                continue
            if pair_usage[row["pair_id"]] >= effective_pair_cap:
                continue
            available_count += 1
            if len(chosen) >= desired_count:
                continue
            chosen.append(row)
            pair_usage[row["pair_id"]] += 1
        if len(chosen) < desired_count:
            warnings.append(
                f"{split}: requested {desired_count} {context_type} examples but only {available_count} are available"
            )
        selected.extend(chosen)
        global_seen_keys.update(duplicate_key(row) for row in chosen)

    if len(selected) < split_size:
        leftovers = [
            row
            for context_type in CONTEXT_WEIGHTS
            for row in shuffled_pools.get(context_type, [])
            if duplicate_key(row) not in global_seen_keys
            and row["template_id"] not in blocked_template_ids
            and pair_usage[row["pair_id"]] < effective_pair_cap
        ]
        rng.shuffle(leftovers)
        needed = split_size - len(selected)
        chosen_leftovers: list[dict[str, Any]] = []
        for row in leftovers:
            if len(chosen_leftovers) >= needed:
                break
            if pair_usage[row["pair_id"]] >= effective_pair_cap:
                continue
            chosen_leftovers.append(row)
            pair_usage[row["pair_id"]] += 1

        selected.extend(chosen_leftovers)
        global_seen_keys.update(duplicate_key(row) for row in chosen_leftovers)
        if len(chosen_leftovers) < needed:
            warnings.append(
                f"{split}: requested {split_size} total examples but only {len(selected)} unique examples are available"
            )

    return selected[:split_size], warnings


def finalize_rows(rows_by_split: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    final_rows: list[dict[str, Any]] = []
    for split in ("train", "dev", "test"):
        for index, row in enumerate(rows_by_split.get(split, []), start=1):
            item_id = f"sft_{split}_{index:04d}"
            final_rows.append(
                {
                    "id": item_id,
                    "split": split,
                    **row,
                    "audio_path": f"{OUTPUT_AUDIO_ROOT}/{item_id}.wav",
                }
            )
    return final_rows


def leakage_warnings(rows: list[dict[str, Any]], pair_split_map: dict[str, set[str]]) -> list[str]:
    warnings: list[str] = []
    train_rows = [row for row in rows if row["split"] == "train"]
    dev_rows = [row for row in rows if row["split"] == "dev"]
    test_rows = [row for row in rows if row["split"] == "test"]
    train_keys = {duplicate_key(row) for row in train_rows}
    dev_keys = {duplicate_key(row) for row in dev_rows}
    test_keys = {duplicate_key(row) for row in test_rows}

    if train_keys & test_keys:
        warnings.append(f"train/test exact duplicate overlap: {len(train_keys & test_keys)}")
    if dev_keys & test_keys:
        warnings.append(f"dev/test exact duplicate overlap: {len(dev_keys & test_keys)}")

    train_pair_ids = {row["pair_id"] for row in train_rows}
    test_pair_ids = {row["pair_id"] for row in test_rows}
    pair_overlap = train_pair_ids & test_pair_ids
    if pair_overlap:
        warnings.append(f"train/test pair_id overlap: {len(pair_overlap)}")
        train_template_ids = {row["template_id"] for row in train_rows}
        test_template_ids = {row["template_id"] for row in test_rows}
        template_overlap = train_template_ids & test_template_ids
        if template_overlap:
            warnings.append(f"train/test template overlap under pair overlap: {len(template_overlap)}")

    if pair_split_map["test"] & pair_split_map["train"]:
        warnings.append("test pair holdout overlaps with train pair set")
    return warnings


def build_summary(
    rows: list[dict[str, Any]],
    *,
    num_examples: int,
    seed: int,
    candidates_path: Path,
    pair_split_map: dict[str, set[str]],
    warnings: list[str],
) -> dict[str, Any]:
    duplicate_count = len(rows) - len({duplicate_key(row) for row in rows})
    context_counts = Counter(row["context_type"] for row in rows)
    split_counter = Counter(row["split"] for row in rows)
    generic_misleading_count = sum(
        1
        for row in rows
        if row["context_type"] == "misleading" and row.get("context_subtype") == "generic_instructional"
    )
    context_subtype_counts = Counter(row.get("context_subtype", "<missing>") for row in rows)
    unique_pair_ids = {row["pair_id"] for row in rows}
    pair_counts = Counter(row["pair_id"] for row in rows)
    return {
        "requested_num_examples": num_examples,
        "total_rows": len(rows),
        "split_counts": dict(split_counter),
        "context_type_counts": dict(context_counts),
        "context_subtype_counts": dict(context_subtype_counts),
        "unique_pair_id_count": len(unique_pair_ids),
        "max_pair_example_count": max(pair_counts.values()) if pair_counts else 0,
        "duplicate_count": duplicate_count,
        "generic_misleading_template_count": generic_misleading_count,
        "pair_split_counts": {split: len(pair_ids) for split, pair_ids in pair_split_map.items()},
        "warnings": warnings,
        "seed": seed,
        "candidates_path": str(candidates_path),
        "status": "sft_manifest_only_no_audio_generated",
    }


def build_sft_manifest(
    candidates_path: Path,
    *,
    num_examples: int = 1000,
    seed: int = 13,
    include_non_core: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    all_candidates = read_jsonl(candidates_path)
    candidates = valid_candidates(all_candidates, include_non_core=include_non_core)
    requested_split_counts = split_counts(num_examples)
    pair_split_map, warnings = assign_pair_splits(
        candidates,
        requested_split_counts=requested_split_counts,
        seed=seed,
    )
    rng = random.Random(seed)
    global_seen_keys: set[tuple[str, str, str, str]] = set()
    rows_by_split: dict[str, list[dict[str, Any]]] = {}

    template_blocklist_for_test: set[str] = set()
    if pair_split_map["test"] & pair_split_map["train"]:
        template_blocklist_for_test = set()

    for split in ("train", "dev", "test"):
        split_candidates = candidate_subset(candidates, pair_split_map[split])
        pools = build_example_pool(split_candidates)
        rows, split_warnings = select_rows_for_split(
            pools,
            split=split,
            split_size=requested_split_counts[split],
            rng=rng,
            global_seen_keys=global_seen_keys,
            blocked_template_ids=template_blocklist_for_test if split == "test" else None,
        )
        rows_by_split[split] = rows
        warnings.extend(split_warnings)

    rows = finalize_rows(rows_by_split)
    warnings.extend(leakage_warnings(rows, pair_split_map))

    for row in rows:
        missing = REQUIRED_MANIFEST_FIELDS - set(row)
        if missing:
            raise ValueError(f"Generated row {row.get('id', '<missing id>')} is missing: {sorted(missing)}")

    summary = build_summary(
        rows,
        num_examples=num_examples,
        seed=seed,
        candidates_path=candidates_path,
        pair_split_map=pair_split_map,
        warnings=warnings,
    )
    summary["include_non_core"] = include_non_core
    summary["input_candidate_count"] = len(all_candidates)
    summary["usable_candidate_count"] = len(candidates)
    summary["excluded_non_core_candidate_count"] = len(all_candidates) - len(candidates)
    return rows, summary


def print_summary(summary: dict[str, Any]) -> None:
    print(f"Total rows: {summary['total_rows']}")
    print(f"Split counts: {summary['split_counts']}")
    print(f"Context type counts: {summary['context_type_counts']}")
    print(f"Context subtype counts: {summary['context_subtype_counts']}")
    print(f"Unique pair_id count: {summary['unique_pair_id_count']}")
    print(f"Duplicate count: {summary['duplicate_count']}")
    print(f"Generic misleading templates: {summary['generic_misleading_template_count']}")
    if summary["warnings"]:
        print("Warnings:")
        for warning in summary["warnings"]:
            print(f"- {warning}")
    else:
        print("Warnings: none")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a 1,000-example minimal-pair SFT manifest without audio generation.",
    )
    parser.add_argument("--candidates-path", type=Path, default=DEFAULT_CANDIDATES_PATH)
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--num-examples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--include-non-core", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    rows, summary = build_sft_manifest(
        args.candidates_path,
        num_examples=args.num_examples,
        seed=args.seed,
        include_non_core=args.include_non_core,
    )

    if args.dry_run:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_path, rows)
    print(f"Wrote {len(rows)} SFT manifest row(s) to {args.output_path}")
    print_summary(summary)


if __name__ == "__main__":
    main()
