"""Static-analysis labeling: run tools, map findings, tie-break strategies."""
from __future__ import annotations

import collections
import json
import random
import subprocess
import sys
from pathlib import Path

from ..common import get_logger, read_jsonl, sha256_text, temp_codefile, write_jsonl
from .static_tools import _load_map, detect_tools

logger = get_logger("label_static")

STRATEGIES = ("most_frequent_cwe", "weighted", "random")

SEVERITY_WEIGHTS = {"high": 3.0, "medium": 2.0, "low": 1.0}
CONFIDENCE_WEIGHTS = {"high": 3.0, "medium": 2.0, "low": 1.0}
TOOL_WEIGHTS = {"bandit": 1.0, "semgrep": 0.8, "codeql": 0.8, "pylint": 0.5,
                "sonarqube": 0.7}


def weighted_scores(findings: list[dict]) -> dict[str, float]:
    """Sum severity * confidence * tool-weight per CWE."""
    scores: dict[str, float] = collections.defaultdict(float)
    for f in findings:
        cwe = f.get("cwe")
        if not cwe:
            continue
        sev = SEVERITY_WEIGHTS.get(str(f.get("severity", "medium")).lower(), 1.0)
        conf = CONFIDENCE_WEIGHTS.get(str(f.get("confidence", "medium")).lower(), 1.0)
        tool = TOOL_WEIGHTS.get(str(f.get("tool", "bandit")).lower(), 0.5)
        scores[cwe] += sev * conf * tool
    return dict(scores)


def resolve_label(findings: list[dict], strategy: str = "most_frequent_cwe",
                  seed: int = 42) -> str:
    """Resolve one label from findings using the paper's three tie-break strategies."""
    cwes = sorted({f["cwe"] for f in findings if f.get("cwe")})
    if not cwes:
        return "SAFE"
    if len(cwes) == 1:
        return cwes[0]

    strategy = str(strategy).lower()
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown labeling strategy: {strategy}")

    counts = collections.Counter(f["cwe"] for f in findings if f.get("cwe"))

    if strategy == "most_frequent_cwe":
        best = max(counts.values())
        return sorted(c for c, n in counts.items() if n == best)[0]

    if strategy == "weighted":
        scores = weighted_scores(findings)
        best = max(scores.values())
        top = [c for c, s in scores.items() if abs(s - best) <= 1e-12]
        if len(top) == 1:
            return top[0]
        top_counts = {c: counts.get(c, 0) for c in top}
        best_n = max(top_counts.values())
        return sorted(c for c, n in top_counts.items() if n == best_n)[0]

    # random: deterministic for a given seed
    rng = random.Random(seed)
    return rng.choice(sorted(cwes))


def _tool_cmd(name: str) -> list[str]:
    exe = Path(sys.executable).parent / name
    if exe.exists():
        return [str(exe)]
    return [sys.executable, "-m", name]


def _run_bandit(code: str, timeout: float) -> list[dict]:
    cmd = _tool_cmd("bandit") + ["-f", "json", "-q"]
    try:
        with temp_codefile(code) as path:
            proc = subprocess.run(cmd + [path], capture_output=True, text=True,
                                  timeout=timeout)
    except (subprocess.TimeoutExpired, OSError) as exc:
        logger.warning("bandit failed: %s", exc)
        return []
    try:
        data = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError:
        logger.warning("bandit invalid json output")
        return []
    mapping = _load_map("bandit")
    findings = []
    for res in data.get("results", []):
        rule = str(res.get("test_id") or res.get("test_name") or "")
        for cwe in mapping.get(rule, []):
            findings.append({
                "cwe": cwe,
                "tool": "bandit",
                "severity": str(res.get("issue_severity", "medium")).lower(),
                "confidence": str(res.get("issue_confidence", "medium")).lower(),
                "rule": rule,
                "line": res.get("line_number"),
            })
    return findings


def _run_pylint(code: str, timeout: float) -> list[dict]:
    cmd = _tool_cmd("pylint") + [
        "--output-format=json", "--disable=all",
        "--enable=W0702,W0703,W0707,W0718,W0719",
    ]
    try:
        with temp_codefile(code) as path:
            proc = subprocess.run(cmd + [path], capture_output=True, text=True,
                                  timeout=timeout)
    except (subprocess.TimeoutExpired, OSError) as exc:
        logger.warning("pylint failed: %s", exc)
        return []
    try:
        data = json.loads(proc.stdout or "[]")
    except json.JSONDecodeError:
        logger.warning("pylint invalid json output")
        return []
    mapping = _load_map("pylint")
    findings = []
    for res in data:
        rule = str(res.get("message-id") or res.get("symbol") or "")
        for cwe in mapping.get(rule, []):
            findings.append({
                "cwe": cwe,
                "tool": "pylint",
                "severity": "medium",
                "confidence": "medium",
                "rule": rule,
                "line": res.get("line"),
            })
    return findings


def _run_semgrep(code: str, timeout: float) -> list[dict]:
    cmd = ["semgrep", "--json", "--quiet", "--config", "auto"]
    try:
        with temp_codefile(code) as path:
            proc = subprocess.run(cmd + [path], capture_output=True, text=True,
                                  timeout=timeout)
    except (subprocess.TimeoutExpired, OSError) as exc:
        logger.warning("semgrep failed: %s", exc)
        return []
    try:
        data = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError:
        return []
    mapping = _load_map("semgrep")
    findings = []
    for res in data.get("results", []):
        rule = str(res.get("check_id", ""))
        cwes = mapping.get(rule) or mapping.get(rule.split(".")[-1]) or []
        for cwe in cwes:
            findings.append({
                "cwe": cwe, "tool": "semgrep", "severity": "medium",
                "confidence": "medium", "rule": rule,
            })
    return findings


_RUNNERS = {"bandit": _run_bandit, "pylint": _run_pylint, "semgrep": _run_semgrep}


def _analyze(code: str, tools: list[str], timeout: float) -> list[dict]:
    findings: list[dict] = []
    for tool in tools:
        runner = _RUNNERS.get(tool)
        if runner is None:
            continue
        findings.extend(runner(code, timeout))
    return findings


def label_snippets(rows: list, strategies: list[str] | None = None,
                   tools: list[str] | None = None, timeout: float = 20.0,
                   label_set: str | None = None, cache_path: str | Path | None = None,
                   seed: int = 42) -> list[dict]:
    """Label snippet rows (dicts or FunctionSnippet) with static analyzers.

    Findings are cached by code hash in a JSONL file (resume-safe). Labels for
    every requested strategy are stored as `label_<strategy>`; `label` is the
    first strategy's result.
    """
    from .labels import LABEL_SETS

    strategies = list(strategies or ["most_frequent_cwe"])
    if tools is None:
        available = detect_tools()
        tools = [t for t in ("bandit", "semgrep", "pylint") if available.get(t)]
    if not tools:
        tools = ["bandit"]
    allowed = set(LABEL_SETS[label_set]) if label_set in LABEL_SETS else None

    cache: dict[str, list[dict]] = {}
    cache_file = Path(cache_path) if cache_path else None
    if cache_file and cache_file.exists():
        for entry in read_jsonl(cache_file):
            if "hash" in entry and "findings" in entry:
                cache[entry["hash"]] = entry["findings"]
    new_cache_entries: list[dict] = []

    out: list[dict] = []
    for item in rows:
        row = item.to_row() if hasattr(item, "to_row") else dict(item)
        code = row["code"]
        code_hash = row.get("code_hash") or sha256_text(code)
        row["code_hash"] = code_hash
        if code_hash in cache:
            findings = cache[code_hash]
        else:
            findings = _analyze(code, tools, timeout)
            cache[code_hash] = findings
            new_cache_entries.append({"hash": code_hash, "findings": findings})
            if findings:
                for f in findings:
                    if allowed is not None and f.get("cwe") not in allowed:
                        continue
                    row.setdefault("findings", []).append(f)
        if cache_file and new_cache_entries:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            import json as _json
            with open(cache_file, "a", encoding="utf-8") as fh:
                for entry in new_cache_entries:
                    fh.write(_json.dumps(entry) + "\n")
            new_cache_entries.clear()

        usable = list(findings)
        if allowed is not None:
            usable = [f for f in usable if f.get("cwe") in allowed]
        row["findings"] = usable
        for idx, strat in enumerate(strategies):
            label = resolve_label(usable, strategy=strat, seed=seed)
            row[f"label_{strat}"] = label
            if idx == 0:
                row["label"] = label
        out.append(row)
    return out
