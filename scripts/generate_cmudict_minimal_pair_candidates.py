#!/usr/bin/env python3
"""Generate offline CMUdict one-phoneme minimal-pair candidates."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from synthetic_phoneme_pipeline.io import write_jsonl
from synthetic_phoneme_pipeline.quality_filters import (
    classify_pair,
    is_core_clean,
    load_quality_config,
    quality_label_for_flags,
    read_word_list,
)


VOWEL_BASES = {
    "AA",
    "AE",
    "AH",
    "AO",
    "AW",
    "AY",
    "EH",
    "ER",
    "EY",
    "IH",
    "IY",
    "OW",
    "OY",
    "UH",
    "UW",
}
ACCENT_DEPENDENT_PAIR_KEYS = {
    tuple(sorted(("cot", "caught"))),
    tuple(sorted(("don", "dawn"))),
    tuple(sorted(("stock", "stalk"))),
}
WORD_RE = re.compile(r"^[a-z]+$")


def normalize_word(raw_word: str) -> str:
    """Normalize a CMUdict word token and drop alternate-pronunciation suffixes."""
    word = re.sub(r"\(\d+\)$", "", raw_word.strip().lower())
    return word


def strip_stress(phoneme: str) -> str:
    return re.sub(r"\d+$", "", phoneme)


def normalize_phonemes_for_compare(phonemes: Iterable[str]) -> tuple[str, ...]:
    return tuple(strip_stress(phoneme.strip().upper()) for phoneme in phonemes if phoneme.strip())


def clean_phonemes_for_output(phonemes: Iterable[str]) -> tuple[str, ...]:
    return tuple(phoneme.strip().upper() for phoneme in phonemes if phoneme.strip())


def is_vowel(phoneme: str) -> bool:
    return strip_stress(phoneme) in VOWEL_BASES


def contrast_type_for(a: str, b: str) -> str:
    a_is_vowel = is_vowel(a)
    b_is_vowel = is_vowel(b)
    if a_is_vowel and b_is_vowel:
        return "vowel"
    if not a_is_vowel and not b_is_vowel:
        return "consonant"
    return "mixed"


def contrast_position_for(index: int, length: int) -> str:
    if index == 0:
        return "initial"
    if index == length - 1:
        return "final"
    return "medial"


def pair_id_for(word_a: str, word_b: str) -> str:
    first, second = sorted((word_a, word_b))
    return f"{first}__{second}"


def read_word_set(path: Path) -> set[str]:
    if not path.exists():
        raise FileNotFoundError(f"Missing word list: {path}")
    words: set[str] = set()
    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        word = raw_line.strip().lower()
        if WORD_RE.fullmatch(word):
            words.add(word)
    if not words:
        raise ValueError(f"No valid lowercase words found in word list: {path}")
    return words


def read_cmudict(path: Path) -> dict[str, list[tuple[str, ...]]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing CMUdict file: {path}")

    pronunciations: dict[str, list[tuple[str, ...]]] = defaultdict(list)
    for line_number, raw_line in enumerate(path.read_text(encoding="latin-1").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith(";;;"):
            continue
        parts = line.split()
        if len(parts) < 2:
            raise ValueError(f"Invalid CMUdict row at {path}:{line_number}")
        word = normalize_word(parts[0])
        if not WORD_RE.fullmatch(word):
            continue
        phonemes = clean_phonemes_for_output(parts[1:])
        if phonemes and phonemes not in pronunciations[word]:
            pronunciations[word].append(phonemes)

    if not pronunciations:
        raise ValueError(f"No pronunciations found in CMUdict file: {path}")
    return dict(pronunciations)


def filter_pronunciations(
    pronunciations: dict[str, list[tuple[str, ...]]],
    *,
    allowed_words: set[str],
) -> tuple[dict[str, tuple[str, ...]], dict[str, list[str]]]:
    filtered: dict[str, tuple[str, ...]] = {}
    rejected: dict[str, list[str]] = {}

    for word, variants in pronunciations.items():
        reasons: list[str] = []
        if word not in allowed_words:
            reasons.append("not_in_common_wordlist")
        if len(variants) != 1:
            reasons.append("multiple_pronunciations")

        if reasons:
            rejected[word] = reasons
            continue
        filtered[word] = variants[0]

    return filtered, rejected


def one_phoneme_difference(
    phonemes_a: tuple[str, ...],
    phonemes_b: tuple[str, ...],
) -> tuple[int, str, str] | None:
    compare_a = normalize_phonemes_for_compare(phonemes_a)
    compare_b = normalize_phonemes_for_compare(phonemes_b)
    if len(compare_a) != len(compare_b):
        return None
    differences = [
        (index, phonemes_a[index], phonemes_b[index])
        for index, (a, b) in enumerate(zip(compare_a, compare_b))
        if a != b
    ]
    if len(differences) != 1:
        return None
    return differences[0]


def phoneme_difference_count(
    phonemes_a: tuple[str, ...],
    phonemes_b: tuple[str, ...],
) -> int | None:
    compare_a = normalize_phonemes_for_compare(phonemes_a)
    compare_b = normalize_phonemes_for_compare(phonemes_b)
    if len(compare_a) != len(compare_b):
        return None
    return sum(1 for a, b in zip(compare_a, compare_b) if a != b)


def build_candidate(
    *,
    word_a: str,
    word_b: str,
    phonemes_a: tuple[str, ...],
    phonemes_b: tuple[str, ...],
    contrast_index: int,
    contrast_a: str | None,
    contrast_b: str | None,
    source: str,
    num_phoneme_differences: int = 1,
    quality_flags: list[str] | None = None,
) -> dict[str, Any]:
    pair_key = tuple(sorted((word_a, word_b)))
    is_homophone = normalize_phonemes_for_compare(phonemes_a) == normalize_phonemes_for_compare(phonemes_b)
    is_accent_dependent = pair_key in ACCENT_DEPENDENT_PAIR_KEYS
    filter_status = "candidate"
    notes: list[str] = ["audio_validation_not_run"]
    if is_homophone:
        filter_status = "homophone"
        notes.append("homophone_spelling_candidate")
    if is_accent_dependent:
        filter_status = "accent_dependent"
        notes.append("accent_dependent_pair")
    quality_flags = quality_flags or []
    if quality_flags and filter_status == "candidate":
        filter_status = "non_core"

    contrast_type = "homophone" if is_homophone else contrast_type_for(contrast_a or "", contrast_b or "")
    contrast_position = "unknown" if is_homophone else contrast_position_for(contrast_index, len(phonemes_a))

    return {
        "pair_id": pair_id_for(word_a, word_b),
        "word_a": word_a,
        "word_b": word_b,
        "phonemes_a": list(phonemes_a),
        "phonemes_b": list(phonemes_b),
        "phoneme_contrast": "NONE" if is_homophone else f"{contrast_a}/{contrast_b}",
        "contrast_type": contrast_type,
        "contrast_position": contrast_position,
        "num_phoneme_differences": num_phoneme_differences,
        "source": source,
        "is_homophone": is_homophone,
        "is_accent_dependent": is_accent_dependent,
        "filter_status": filter_status,
        "quality_label": quality_label_for_flags(quality_flags),
        "quality_flags": quality_flags,
        "is_core_clean": is_core_clean(quality_flags),
        "notes": "; ".join(notes),
    }


def generate_candidates(
    *,
    cmudict_path: Path,
    common_words_path: Path,
    source: str = "filtered_cmudict",
    include_homophones: bool = False,
    include_non_core: bool = False,
    blocklist_path: Path | None = None,
    allowlist_path: Path | None = None,
    min_word_length: int = 3,
    max_word_length: int = 12,
    max_pairs: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    pronunciations = read_cmudict(cmudict_path)
    allowed_words = read_word_set(common_words_path)
    quality_config = load_quality_config()
    blocklist_words = read_word_list(blocklist_path)
    allowlist_words = read_word_list(allowlist_path)
    filtered, rejected_words = filter_pronunciations(
        pronunciations,
        allowed_words=allowed_words,
    )

    candidates: list[dict[str, Any]] = []
    skipped_non_core_count = 0
    words = sorted(filtered)
    for left_index, word_a in enumerate(words):
        phonemes_a = filtered[word_a]
        for word_b in words[left_index + 1:]:
            phonemes_b = filtered[word_b]
            difference_count = phoneme_difference_count(phonemes_a, phonemes_b)
            if difference_count == 0:
                if not include_homophones:
                    continue
                quality_flags = classify_pair(
                    word_a,
                    word_b,
                    is_homophone=True,
                    is_accent_dependent=tuple(sorted((word_a, word_b))) in ACCENT_DEPENDENT_PAIR_KEYS,
                    config=quality_config,
                    blocklist_words=blocklist_words,
                    allowlist_words=allowlist_words,
                    min_word_length=min_word_length,
                    max_word_length=max_word_length,
                )
                candidate = build_candidate(
                    word_a=word_a,
                    word_b=word_b,
                    phonemes_a=phonemes_a,
                    phonemes_b=phonemes_b,
                    contrast_index=-1,
                    contrast_a=None,
                    contrast_b=None,
                    source=source,
                    num_phoneme_differences=0,
                    quality_flags=quality_flags,
                )
                if not include_non_core and not candidate["is_core_clean"] and not candidate["is_homophone"]:
                    skipped_non_core_count += 1
                    continue
                candidates.append(candidate)
                if max_pairs is not None and len(candidates) >= max_pairs:
                    break
                continue
            difference = one_phoneme_difference(phonemes_a, phonemes_b)
            if difference is None:
                continue
            contrast_index, contrast_a, contrast_b = difference
            is_accent_dependent = tuple(sorted((word_a, word_b))) in ACCENT_DEPENDENT_PAIR_KEYS
            quality_flags = classify_pair(
                word_a,
                word_b,
                is_homophone=False,
                is_accent_dependent=is_accent_dependent,
                config=quality_config,
                blocklist_words=blocklist_words,
                allowlist_words=allowlist_words,
                min_word_length=min_word_length,
                max_word_length=max_word_length,
            )
            candidate = build_candidate(
                word_a=word_a,
                word_b=word_b,
                phonemes_a=phonemes_a,
                phonemes_b=phonemes_b,
                contrast_index=contrast_index,
                contrast_a=contrast_a,
                contrast_b=contrast_b,
                source=source,
                num_phoneme_differences=1,
                quality_flags=quality_flags,
            )
            if not include_non_core and not candidate["is_core_clean"]:
                skipped_non_core_count += 1
                continue
            candidates.append(candidate)
            if max_pairs is not None and len(candidates) >= max_pairs:
                break
        if max_pairs is not None and len(candidates) >= max_pairs:
            break

    summary = {
        "cmudict_path": str(cmudict_path),
        "common_words_path": str(common_words_path),
        "source": source,
        "num_cmudict_words": len(pronunciations),
        "num_filtered_words": len(filtered),
        "num_rejected_words": len(rejected_words),
        "num_candidates": len(candidates),
        "num_core_clean_candidates": sum(1 for candidate in candidates if candidate["is_core_clean"]),
        "num_non_core_candidates": sum(1 for candidate in candidates if not candidate["is_core_clean"]),
        "num_skipped_non_core_candidates": skipped_non_core_count,
        "include_homophones": include_homophones,
        "include_non_core": include_non_core,
        "blocklist_path": str(blocklist_path) if blocklist_path else None,
        "allowlist_path": str(allowlist_path) if allowlist_path else None,
        "min_word_length": min_word_length,
        "max_word_length": max_word_length,
        "max_pairs": max_pairs,
        "status": "candidate_generation_only_no_audio_generated",
    }
    return candidates, summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate one-phoneme CMUdict minimal-pair candidates without audio generation.",
    )
    parser.add_argument(
        "--cmudict-path",
        type=Path,
        default=Path("external/cmudict/cmudict.dict"),
    )
    parser.add_argument(
        "--common-words-path",
        "--wordlist-path",
        dest="common_words_path",
        type=Path,
        default=Path("external/wordlists/common_words.txt"),
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("data/cmudict_minimal_pair_candidates.jsonl"),
    )
    parser.add_argument("--source", default="filtered_cmudict")
    parser.add_argument("--include-homophones", action="store_true")
    parser.add_argument("--include-non-core", action="store_true")
    parser.add_argument("--blocklist-path", type=Path)
    parser.add_argument("--allowlist-path", type=Path)
    parser.add_argument("--min-word-length", type=int, default=3)
    parser.add_argument("--max-word-length", type=int, default=12)
    parser.add_argument("--max-pairs", type=int)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.max_pairs is not None and args.max_pairs < 0:
        raise ValueError("--max-pairs must be non-negative")
    if args.min_word_length < 1:
        raise ValueError("--min-word-length must be positive")
    if args.max_word_length < args.min_word_length:
        raise ValueError("--max-word-length must be greater than or equal to --min-word-length")

    candidates, summary = generate_candidates(
        cmudict_path=args.cmudict_path,
        common_words_path=args.common_words_path,
        source=args.source,
        include_homophones=args.include_homophones,
        include_non_core=args.include_non_core,
        blocklist_path=args.blocklist_path,
        allowlist_path=args.allowlist_path,
        min_word_length=args.min_word_length,
        max_word_length=args.max_word_length,
        max_pairs=args.max_pairs,
    )
    if args.dry_run:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_path, candidates)
    print(f"Wrote {len(candidates)} candidate row(s) to {args.output_path}")


if __name__ == "__main__":
    main()
