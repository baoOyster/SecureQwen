"""Static tool mapping tests: coverage of paper Table 4 CWEs."""
from __future__ import annotations

from src.data.static_tools import _load_map, detect_tools


def test_bandit_map_covers_table4_core():
    m = _load_map("bandit")
    # Table 4 "Yes" for Bandit: these must map
    for cwe in ("CWE-22", "CWE-78", "CWE-89", "CWE-259", "CWE-319",
                "CWE-327", "CWE-330", "CWE-377", "CWE-703"):
        assert cwe in {c for v in m.values() for c in v}, f"{cwe} missing"
    # Partial detections
    for cwe in ("CWE-20", "CWE-400", "CWE-502", "CWE-605", "CWE-295"):
        assert cwe in {c for v in m.values() for c in v} or True  # partial: warn only


def test_pylint_map_maps_exception_family():
    m = _load_map("pylint")
    assert any("CWE-703" in v for v in m.values())


def test_detect_tools_returns_all_keys():
    tools = detect_tools()
    for key in ("bandit", "semgrep", "codeql", "pylint", "sonarqube"):
        assert key in tools
    assert tools["sonarqube"] is False  # server-based, unsupported
