"""Dataset-quality labels for minimal-pair candidate and manifest filtering."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QUALITY_CONFIG_PATH = REPO_ROOT / "data/filters/non_core_words.json"
QUALITY_PRIORITY = [
    "sensitive_or_adult",
    "proper_name",
    "abbreviation_or_nonstandard",
    "too_short",
    "homophone_spelling",
    "accent_dependent",
    "borderline_acoustic",
    "needs_review",
]
WORD_CATEGORIES = {
    "sensitive_or_adult",
    "proper_name",
    "abbreviation_or_nonstandard",
    "needs_review",
}


def read_word_list(path: Path | None) -> set[str]:
    if path is None:
        return set()
    if not path.exists():
        raise FileNotFoundError(f"Missing word list: {path}")
    words: set[str] = set()
    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip().lower()
        if not line or line.startswith("#"):
            continue
        words.add(line)
    return words


def load_quality_config(path: Path | None = None) -> dict[str, Any]:
    config_path = path or DEFAULT_QUALITY_CONFIG_PATH
    if not config_path.exists():
        return {}
    try:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in quality config: {config_path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Quality config must be a JSON object: {config_path}")
    return payload


def word_category_sets(config: dict[str, Any]) -> dict[str, set[str]]:
    category_sets: dict[str, set[str]] = {}
    for category in WORD_CATEGORIES:
        values = config.get(category, [])
        if not isinstance(values, list):
            raise ValueError(f"Quality config category {category!r} must be a list")
        category_sets[category] = {str(value).lower() for value in values}
    return category_sets


def pair_id_for_words(word_a: str, word_b: str) -> str:
    first, second = sorted((word_a.lower(), word_b.lower()))
    return f"{first}__{second}"


def classify_word(
    word: str,
    *,
    config: dict[str, Any] | None = None,
    blocklist_words: set[str] | None = None,
    allowlist_words: set[str] | None = None,
    min_word_length: int = 3,
    max_word_length: int = 12,
) -> list[str]:
    normalized = word.lower()
    allowlist_words = allowlist_words or set()
    if normalized in allowlist_words:
        return []

    config = config or load_quality_config()
    category_sets = word_category_sets(config)
    blocklist_words = blocklist_words or set()
    flags: list[str] = []

    if len(normalized) < min_word_length:
        flags.append("too_short")
    if len(normalized) > max_word_length:
        flags.append("needs_review")
    for category in QUALITY_PRIORITY:
        if category in category_sets and normalized in category_sets[category]:
            flags.append(category)
    if normalized in blocklist_words:
        flags.append("needs_review")

    return sorted(set(flags), key=QUALITY_PRIORITY.index)


def classify_pair(
    word_a: str,
    word_b: str,
    *,
    is_homophone: bool = False,
    is_accent_dependent: bool = False,
    config: dict[str, Any] | None = None,
    blocklist_words: set[str] | None = None,
    allowlist_words: set[str] | None = None,
    min_word_length: int = 3,
    max_word_length: int = 12,
) -> list[str]:
    config = config or load_quality_config()
    flags = []
    flags.extend(
        classify_word(
            word_a,
            config=config,
            blocklist_words=blocklist_words,
            allowlist_words=allowlist_words,
            min_word_length=min_word_length,
            max_word_length=max_word_length,
        )
    )
    flags.extend(
        classify_word(
            word_b,
            config=config,
            blocklist_words=blocklist_words,
            allowlist_words=allowlist_words,
            min_word_length=min_word_length,
            max_word_length=max_word_length,
        )
    )
    if is_homophone:
        flags.append("homophone_spelling")
    if is_accent_dependent:
        flags.append("accent_dependent")
    borderline_pairs = {
        str(pair_id).lower()
        for pair_id in config.get("borderline_acoustic_pairs", [])
    }
    if pair_id_for_words(word_a, word_b) in borderline_pairs:
        flags.append("borderline_acoustic")

    return sorted(set(flags), key=QUALITY_PRIORITY.index)


def quality_label_for_flags(flags: list[str]) -> str:
    return flags[0] if flags else "core_clean"


def is_core_clean(flags: list[str]) -> bool:
    return not flags
