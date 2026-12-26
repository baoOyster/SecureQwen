"""Detect available static analyzers and load their rule->CWE maps."""
from __future__ import annotations

import importlib.util
import shutil
from functools import lru_cache
from pathlib import Path

import yaml

MAP_DIR = Path(__file__).resolve().parent / "tool_maps"


@lru_cache(maxsize=None)
def _load_map(tool: str) -> dict[str, list[str]]:
    """Load tool_maps/<tool>.yaml; values normalized to lists of CWE ids."""
    path = MAP_DIR / f"{tool}.yaml"
    if not path.exists():
        return {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    out: dict[str, list[str]] = {}
    for rule, cwes in raw.items():
        if cwes is None:
            continue
        if isinstance(cwes, str):
            cwes = [cwes]
        out[str(rule)] = [str(c) for c in cwes]
    return out


def _python_has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def detect_tools() -> dict[str, bool]:
    """Availability of the five Table-4 labelers (sonarqube needs a server)."""
    return {
        "bandit": _python_has_module("bandit") or shutil.which("bandit") is not None,
        "semgrep": shutil.which("semgrep") is not None,
        "codeql": shutil.which("codeql") is not None,
        "pylint": _python_has_module("pylint") or shutil.which("pylint") is not None,
        "sonarqube": False,
    }
