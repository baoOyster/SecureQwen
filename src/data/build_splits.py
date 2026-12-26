"""Deduplication, class balancing, stratified split, leakage assertions."""
from __future__ import annotations

import collections
import random
import re

from ..common import sha256_text, stable_int
from .labels import LABEL_SETS, UNK

_PUNCT_RE = re.compile(r"\s*([=+\-*/%<>!&|,:;(){}\[\]])\s*")


def _strip_line_comment(line: str) -> str:
    # Best-effort comment stripping for unparseable snippets (tests only).
    idx = line.find("#")
    return line if idx < 0 else line[:idx]


def normalize_code(code: str, strip_comments: bool = False) -> str:
    """Whitespace/comment-insensitive canonical text."""
    lines = []
    for line in code.splitlines():
        if strip_comments:
            line = _strip_line_comment(line)
        line = line.strip()
        if not line:
            continue
        line = re.sub(r"\s+", " ", line)
        line = _PUNCT_RE.sub(r"\1", line)
        lines.append(line)
    return "\n".join(lines)


def dedup_key(code: str) -> str:
    """Exact content hash (stability test pins trailing-newline sensitivity)."""
    return sha256_text(code)


def deduplicate(rows: list[dict], normalize: bool = False,
                strip_comments: bool = False) -> tuple[list[dict], list[dict]]:
    seen: set[str] = set()
    kept: list[dict] = []
    dropped: list[dict] = []
    use_norm = normalize or strip_comments
    for row in rows:
        code = row.get("code", "")
        key = sha256_text(normalize_code(code, strip_comments=strip_comments)) \
            if use_norm else (row.get("dedup_key") or dedup_key(code))
        if key in seen:
            dropped.append(row)
            continue
        seen.add(key)
        row = dict(row)
        row["dedup_key"] = key
        kept.append(row)
    return kept, dropped


def balance_classes(rows: list[dict], label_set: str = "function_level",
                    min_class_count: int = 1000, cwe_cap: int = 10000,
                    safe_cap: int = 30000) -> tuple[list[dict], dict[str, int]]:
    labels = list(LABEL_SETS[label_set])
    by_label: dict[str, list[dict]] = collections.defaultdict(list)
    for row in rows:
        by_label[row.get("label")].append(row)
    balanced: list[dict] = []
    skipped: dict[str, int] = {}
    for label in labels:
        items = by_label.get(label, [])
        if len(items) < min_class_count:
            if items:
                skipped[label] = len(items)
            continue
        cap = safe_cap if label == "SAFE" else cwe_cap
        balanced.extend(items[:cap])
    for label, items in by_label.items():
        if label not in labels and items:
            skipped[str(label)] = len(items)
    return balanced, skipped


def stratified_split(rows: list[dict], test_size: float = 0.1,
                     val_size: float = 0.0, seed: int = 42
                     ) -> tuple[list[dict], list[dict], list[dict]]:
    by_label: dict[str, list[dict]] = collections.defaultdict(list)
    for row in rows:
        by_label[str(row.get("label"))].append(row)
    train: list[dict] = []
    val: list[dict] = []
    test: list[dict] = []
    for label in sorted(by_label):
        items = list(by_label[label])
        rng = random.Random(seed + stable_int(label))
        rng.shuffle(items)
        n = len(items)
        n_test = int(round(n * test_size)) if test_size > 0 else 0
        n_val = int(round(n * val_size)) if val_size > 0 else 0
        if n_test + n_val > n:
            n_val = max(n - n_test, 0)
        test.extend(items[:n_test])
        val.extend(items[n_test:n_test + n_val])
        train.extend(items[n_test + n_val:])
    return train, val, test


def _keys(rows: list[dict]) -> set[str]:
    keys = set()
    for row in rows:
        key = row.get("dedup_key")
        if key is None:
            key = dedup_key(row.get("code", ""))
        keys.add(key)
    return keys


def assert_no_leakage(*splits: list[dict]) -> None:
    seen: dict[str, int] = {}
    for idx, split in enumerate(splits):
        keys = _keys(split)
        for key in keys:
            if key in seen and seen[key] != idx:
                raise AssertionError(
                    f"leakage: dedup_key {key[:12]} present in splits "
                    f"{seen[key]} and {idx}")
            seen[key] = idx


def build_splits(rows: list[dict], label_set: str = "function_level",
                 min_class_count: int = 1000, cwe_cap: int = 10000,
                 safe_cap: int = 30000, test_size: float = 0.1,
                 val_size: float = 0.0, seed: int = 42,
                 normalize_dedup: bool = False,
                 strip_comments: bool = False) -> dict:
    """Dedup -> balance -> stratified split (zero cross-split leakage)."""
    unk_count = sum(1 for r in rows if r.get("label") == UNK)
    usable = [r for r in rows if r.get("label") not in (None, UNK)]
    deduped, dropped = deduplicate(
        usable, normalize=normalize_dedup, strip_comments=strip_comments)
    balanced, skipped = balance_classes(
        deduped, label_set=label_set, min_class_count=min_class_count,
        cwe_cap=cwe_cap, safe_cap=safe_cap)
    train, val, test = stratified_split(
        balanced, test_size=test_size, val_size=val_size, seed=seed)
    assert_no_leakage(train, val, test)
    return {
        "train": train,
        "val": val,
        "test": test,
        "unk_count": unk_count,
        "deduped": len(dropped),
        "skipped": skipped,
    }
