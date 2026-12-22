"""Dedup/no-leakage and balancing tests."""
from __future__ import annotations

import collections
import textwrap

import pytest

from src.data.build_splits import (
    assert_no_leakage,
    balance_classes,
    build_splits,
    dedup_key,
    deduplicate,
    normalize_code,
    stratified_split,
)


def mk(code: str, label: str, i: int = 0):
    code = textwrap.dedent(code).strip("\n")
    return {"code": code, "label": label, "code_hash": None,
            "dedup_key": dedup_key(code), "idx": i}


def test_identical_code_deduped():
    rows = [mk("def f():\n    x = 1\n    return x", "SAFE", i) for i in range(5)]
    kept, dropped = deduplicate(rows)
    assert len(kept) == 1 and len(dropped) == 4


def test_whitespace_normalization_dedup():
    a = "def f():\n    x = 1\n    return x"
    b = "def f():\n        x = 1\n    return x"      # deeper indent, same AST
    c = "def f():\n    x=1\n    return x"           # spacing-only variant
    rows = [mk(a, "SAFE"), mk(b, "SAFE"), mk(c, "SAFE")]
    kept, _ = deduplicate(rows, normalize=True)
    assert len(kept) == 1


def test_comment_strip_dedup():
    # AST-canonical normalization drops comments entirely (not in the AST).
    a = "def f():\n    x = 1  # secret comment\n    return x"
    b = "def f():\n    x = 1  # other comment\n    return x"
    rows = [mk(a, "SAFE"), mk(b, "SAFE")]
    kept, _ = deduplicate(rows, strip_comments=True)
    assert len(kept) == 1


def test_distinct_code_not_deduped():
    rows = [mk("def f():\n    x = 1\n    return x", "SAFE"),
            mk("def g():\n    y = 2\n    return y", "SAFE")]
    kept, dropped = deduplicate(rows)
    assert len(kept) == 2 and dropped == []


def test_no_split_leakage_exact_dups():
    dup = "def f():\n    x = 1\n    return x"
    rows = [mk(dup, "SAFE")] * 20 + [
        mk(f"def f{i}():\n    a = {i}\n    return a", "SAFE") for i in range(20)
    ]
    arts = build_splits(rows, label_set="function_level", min_class_count=10,
                        cwe_cap=100, safe_cap=100, test_size=0.2)
    assert_no_leakage(arts["train"], arts["val"], arts["test"])
    keys = [r["dedup_key"] for r in arts["train"] + arts["test"] + arts["val"]]
    assert len(keys) == len(set(keys))


def test_leakage_assertion_fires():
    row = mk("def f():\n    x = 1\n    return x", "SAFE")
    with pytest.raises(AssertionError):
        assert_no_leakage([row], [], [dict(row)])


def test_balance_caps_and_floor():
    rows = []
    for i in range(20):
        rows.append(mk(f"def f{i}():\n    x = {i}\n    return x", "SAFE"))
    for i in range(12):
        rows.append(mk(f"def g{i}():\n    y = {i}\n    return y", "CWE-78"))
    for i in range(5):
        rows.append(mk(f"def h{i}():\n    z = {i}\n    return z", "CWE-295"))
    balanced, skipped = balance_classes(
        rows, label_set="function_level", min_class_count=10,
        cwe_cap=10, safe_cap=10)
    labels = collections.Counter(r["label"] for r in balanced)
    assert labels["SAFE"] == 10          # capped
    assert labels["CWE-78"] == 10        # capped
    assert "CWE-295" not in labels       # below floor
    assert skipped.get("CWE-295") == 5


def test_stratified_split_preserves_ratio():
    rows = [mk(f"def f{i}():\n    x = {i}\n    return x", "SAFE") for i in range(100)]
    rows += [mk(f"def g{i}():\n    y = {i}\n    return y", "CWE-78") for i in range(50)]
    train, val, test = stratified_split(rows, test_size=0.1, val_size=0.0, seed=42)
    assert len(test) == 15              # 10% of 150
    assert len(train) == 135
    assert len(val) == 0
    # per-class proportions preserved
    tr_safe = sum(1 for r in train if r["label"] == "SAFE")
    te_safe = sum(1 for r in test if r["label"] == "SAFE")
    assert tr_safe == 90 and te_safe == 10


def test_dedup_key_stability():
    code = "def f():\n    return 1\n"
    assert dedup_key(code) == dedup_key(code)
    assert dedup_key(code) != dedup_key(code + "\n\n")
