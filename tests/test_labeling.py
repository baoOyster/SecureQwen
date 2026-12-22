"""CWE tie-breaking tests: most_frequent_cwe, weighted, random determinism."""
from __future__ import annotations

import collections

import pytest

from src.data.label_static import resolve_label, weighted_scores


def F(cwe, tool="bandit", severity="high", confidence="high", rule="B000"):
    return {"cwe": cwe, "tool": tool, "severity": severity,
            "confidence": confidence, "rule": rule}


def test_empty_findings_is_safe():
    assert resolve_label([], strategy="most_frequent_cwe") == "SAFE"
    assert resolve_label([], strategy="weighted") == "SAFE"
    assert resolve_label([], strategy="random") == "SAFE"


def test_single_finding():
    assert resolve_label([F("CWE-78")], strategy="most_frequent_cwe") == "CWE-78"
    assert resolve_label([F("CWE-78")], strategy="weighted") == "CWE-78"


def test_most_frequent_tie_break_deterministic():
    f1 = F("CWE-78", rule="B602")
    f2 = F("CWE-89", rule="B608")
    # 1-1 tie: deterministic lexicographic pick
    lab1 = resolve_label([f1, f2], strategy="most_frequent_cwe")
    lab2 = resolve_label([f2, f1], strategy="most_frequent_cwe")
    assert lab1 == lab2 == "CWE-78"  # sorted candidates -> lowest CWE id wins


def test_most_frequent_counts():
    fs = [F("CWE-78"), F("CWE-78"), F("CWE-89")]
    assert resolve_label(fs, strategy="most_frequent_cwe") == "CWE-78"
    assert resolve_label(list(reversed(fs)), strategy="most_frequent_cwe") == "CWE-78"


def test_weighted_prefers_higher_score():
    fs = [
        F("CWE-89", severity="low", confidence="low"),
        F("CWE-78", severity="high", confidence="high"),
    ]
    assert resolve_label(fs, strategy="weighted") == "CWE-78"
    scores = weighted_scores(fs)
    assert scores["CWE-78"] > scores["CWE-89"]


def test_weighted_tool_weights_apply():
    fs = [
        F("CWE-89", tool="bandit", severity="high", confidence="high"),
        F("CWE-22", tool="pylint", severity="high", confidence="high"),
    ]
    scores = weighted_scores(fs)
    assert scores["CWE-89"] > scores["CWE-22"]  # pylint weighted 0.5


def test_weighted_tie_falls_back_to_frequency_then_id():
    # Identical finding metadata -> identical weights (score = 1.0 each)
    fs = [F("CWE-89"), F("CWE-89"), F("CWE-78")]
    scores = weighted_scores(fs)
    assert scores["CWE-89"] == 2.0 * scores["CWE-78"]  # 2 identical findings
    # Tie -> frequency fallback: CWE-89 appears twice
    assert resolve_label(fs, strategy="weighted") == "CWE-89"
    # Frequency tie (1-1) -> lexicographic fallback
    fs2 = [F("CWE-89"), F("CWE-78")]
    assert resolve_label(fs2, strategy="weighted") == "CWE-78"


def test_random_is_deterministic_given_seed():
    fs = [F("CWE-78"), F("CWE-89"), F("CWE-22")]
    r1 = resolve_label(fs, strategy="random", seed=42)
    r2 = resolve_label(fs, strategy="random", seed=42)
    assert r1 == r2
    assert r1 in {"CWE-78", "CWE-89", "CWE-22"}


def test_random_seeded_varies_over_population():
    fs = [F("CWE-78"), F("CWE-89"), F("CWE-22"), F("CWE-20"), F("CWE-502")]
    picks = {resolve_label(fs, strategy="random", seed=s) for s in range(20)}
    # with 20 seeds over 5 candidates the pick set should exceed 1
    assert len(picks) > 1


def test_unknown_strategy_raises():
    # A single distinct CWE returns early regardless of strategy; unknown
    # strategies must raise only when multiple distinct CWEs reach dispatch.
    assert resolve_label([F("CWE-78")], strategy="nope") == "CWE-78"
    with pytest.raises(ValueError, match="unknown labeling strategy"):
        resolve_label([F("CWE-78"), F("CWE-89")], strategy="nope")


def test_strategies_agree_when_unambiguous():
    fs = [F("CWE-502")] * 3
    for strat in ("most_frequent_cwe", "weighted", "random"):
        assert resolve_label(fs, strategy=strat) == "CWE-502"
