"""Build the labeled dataset: collect -> extract -> label -> split -> stats.

CLI is invoked by `python -m src.run --mode data ...` (argv passthrough) and
can also run standalone. Mode A = official files under data/raw/pythonvulndb;
Mode B = reconstructed pipeline (CodeParrot + optional GitHub + synthetic).
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from ..common import (
    get_logger, iter_jsonl, load_config, project_path, write_json, write_jsonl,
)
from .build_splits import build_splits
from .collect_codeparrot import collect as collect_codeparrot
from .extract_functions import extract_or_unk
from .generate_synthetic import generate_safe_dryrun, generate_vulnerable_dryrun
from .label_static import label_snippets
from .labels import LABEL_SETS
from .load_official import load_official_file
from .scrape_github import collect as scrape_github
from .static_tools import detect_tools

logger = get_logger("build_dataset")

OFFICIAL_SUFFIXES = (".csv", ".jsonl", ".parquet", ".pq")
TASK_CONFIGS = {
    "function_level": "configs/function_level.yaml",
    "source_code_level": "configs/source_code_level.yaml",
    "vudenc": "configs/vudenc.yaml",
}


def mode_a_available() -> bool:
    raw = project_path("data", "raw", "pythonvulndb")
    if not raw.exists():
        return False
    return any(p.suffix.lower() in OFFICIAL_SUFFIXES
               for p in raw.rglob("*") if p.is_file())


def _label_counts(rows: list[dict]) -> dict[str, int]:
    return dict(collections.Counter(str(r.get("label")) for r in rows))


def _write_splits(out_dir: Path, artifacts: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        rows = artifacts.get(split, [])
        if split == "val" and not rows:
            continue
        write_jsonl(out_dir / f"{split}.jsonl", rows)


def _ingest_files(path: Path, source: str) -> list[dict]:
    snippets: list[dict] = []
    if not path.exists():
        return snippets
    for rec in iter_jsonl(path):
        code = rec.get("code")
        if not isinstance(code, str):
            continue
        for snip in extract_or_unk(
            code, source=source,
            file_id=rec.get("file_id") or rec.get("repo_name"),
        ):
            snippets.append(snip.to_row())
    return snippets


def build_from_raw(cfg: dict, label_set: str) -> dict:
    """Mode A loader entry point (used by run.py)."""
    raw = project_path("data", "raw", "pythonvulndb")
    rows: list[dict] = []
    if raw.exists():
        for path in sorted(raw.rglob("*")):
            if path.is_file() and path.suffix.lower() in OFFICIAL_SUFFIXES:
                rows.extend(load_official_file(path))
    return _finish(rows, cfg, label_set, mode="A", extra={})


def _finish(rows: list[dict], cfg: dict, label_set: str, mode: str,
            extra: dict) -> dict:
    data_cfg = cfg.get("data", {})
    strategies = list(data_cfg.get("strategies") or ["most_frequent_cwe"])
    if isinstance(strategies, str):
        strategies = [strategies]
    artifacts = build_splits(
        rows,
        label_set=label_set,
        min_class_count=int(data_cfg.get("min_class_count", 1000)),
        cwe_cap=int(data_cfg.get("cwe_cap", 10000)),
        safe_cap=int(data_cfg.get("safe_cap", 30000)),
        test_size=float(data_cfg.get("test_size", 0.1)),
        val_size=float(data_cfg.get("val_size", 0.0)),
        seed=int(cfg.get("seed", 42)),
        normalize_dedup=bool(data_cfg.get("normalize_dedup", False)),
        strip_comments=bool(data_cfg.get("strip_comments", False)),
    )
    out_dir = Path(cfg.get("paths", {}).get("processed", "data/processed")) / label_set
    _write_splits(out_dir, artifacts)
    tool_cwe: dict[str, dict[str, int]] = collections.defaultdict(
        lambda: collections.defaultdict(int))
    for split in ("train", "val", "test"):
        for row in artifacts.get(split, []):
            for f in row.get("findings", []) or []:
                tool_cwe[str(f.get("tool", "?"))][str(f.get("cwe"))] += 1
    stats = {
        "mode": mode,
        "reconstructed": mode == "B",
        "label_set": label_set,
        "split": {k: len(artifacts.get(k, [])) for k in ("train", "val", "test")},
        "splits": {
            split: {
                "rows": len(artifacts.get(split, [])),
                "label_counts": _label_counts(artifacts.get(split, [])),
            } for split in ("train", "val", "test")
        },
        "unk_count": artifacts.get("unk_count", 0),
        "deduped": artifacts.get("deduped", 0),
        "skipped": artifacts.get("skipped", {}),
        "strategies": strategies,
        "tool_cwe_counts": {k: dict(v) for k, v in tool_cwe.items()},
        **extra,
    }
    write_json(out_dir / "dataset_stats.json", stats)
    logger.info("dataset %s: train=%d test=%d -> %s", mode,
                stats["splits"]["train"]["rows"],
                stats["splits"]["test"]["rows"], out_dir)
    return stats


def _build_mode_b(cfg: dict, args, label_set: str) -> dict:
    interim = Path(cfg.get("paths", {}).get("interim", "data/interim"))
    processed = Path(cfg.get("paths", {}).get("processed", "data/processed")) / label_set
    interim.mkdir(parents=True, exist_ok=True)
    processed.mkdir(parents=True, exist_ok=True)
    snippets: list[dict] = []

    if args.codeparrot:
        cp_file = interim / "codeparrot_files.jsonl"
        if cp_file.exists() and cp_file.stat().st_size > 0:
            logger.info("reusing cached codeparrot files at %s", cp_file)
        else:
            collect_codeparrot(
                mode=args.codeparrot_mode, max_files=args.codeparrot_max_files,
                max_shards=args.codeparrot_max_shards,
                start_shard=args.start_shard, out=cp_file,
            )
        snippets.extend(_ingest_files(cp_file, "codeparrot"))

    if args.github:
        gh_file = interim / "github_files.jsonl"
        scrape_github(max_files_per_keyword=100, out=gh_file)
        snippets.extend(_ingest_files(gh_file, "github"))

    if args.synthetic and args.synthetic_mode == "dry-run":
        n_total = max(int(args.synthetic_max_items), 1)
        n_safe = n_total // 2
        syn = generate_safe_dryrun(n_safe)
        syn += generate_vulnerable_dryrun(max(n_total - n_safe, 0))
        synthetic_file = interim / "synthetic_dryrun.jsonl"
        write_jsonl(synthetic_file, syn)
        snippets.extend(_ingest_files(synthetic_file, "synthetic"))

    available = detect_tools()
    if args.tools:
        requested = [t.strip() for t in args.tools.split(",") if t.strip()]
        tools = [t for t in requested if available.get(t)]
        skipped = [t for t in requested if not available.get(t)]
        if skipped:
            logger.info("requested analyzers unavailable (skipped): %s", skipped)
    else:
        tools = [t for t in ("bandit", "pylint", "semgrep") if available.get(t)]
    if not tools:
        tools = ["bandit"]
    missing = [k for k in ("semgrep", "codeql", "sonarqube", "pylint")
               if not available.get(k)]
    if missing:
        logger.info("analyzer availability: missing (skipped): %s", missing)

    strategies = list(args.strategies.split(",")) if args.strategies else \
        list(cfg.get("data", {}).get("strategies") or ["most_frequent_cwe"])
    cache_file = interim / ("labeling_cache_%s.jsonl" % "-".join(tools))
    labeled = label_snippets(
        snippets, strategies=strategies, tools=tools,
        timeout=float(cfg.get("data", {}).get("analyzer_timeout", 20.0)),
        label_set=label_set, cache_path=cache_file,
        seed=int(args.seed),
    )
    extra = {
        "tools": available,
        "tools_used": tools,
        "sources": {
            "codeparrot": args.codeparrot,
            "github": args.github,
            "synthetic": bool(args.synthetic),
        },
        "n_snippets": len(labeled),
    }
    return _finish(labeled, cfg, label_set, mode="B", extra=extra)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Build labeled dataset")
    ap.add_argument("--mode", choices=["auto", "A", "B"], default="auto")
    ap.add_argument("--label-set", default="function_level",
                    choices=list(LABEL_SETS))
    ap.add_argument("--config", default=None)
    ap.add_argument("--codeparrot", action="store_true", dest="codeparrot",
                    default=True)
    ap.add_argument("--no-codeparrot", action="store_false", dest="codeparrot")
    ap.add_argument("--codeparrot-mode", choices=["shard", "stream"],
                    default="shard")
    ap.add_argument("--codeparrot-max-files", type=int, default=2000)
    ap.add_argument("--codeparrot-max-shards", type=int, default=1)
    ap.add_argument("--start-shard", type=int, default=0)
    ap.add_argument("--github", action="store_true", dest="github", default=False)
    ap.add_argument("--no-github", action="store_false", dest="github")
    ap.add_argument("--synthetic", action="store_true", dest="synthetic",
                    default=False)
    ap.add_argument("--no-synthetic", action="store_false", dest="synthetic")
    ap.add_argument("--synthetic-mode", default="dry-run")
    ap.add_argument("--synthetic-max-items", type=int, default=600)
    ap.add_argument("--strategies", default="most_frequent_cwe")
    ap.add_argument("--tools", default="",
                    help="comma-separated analyzers, e.g. bandit or bandit,pylint")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    cfg_path = args.config or TASK_CONFIGS.get(args.label_set,
                                               "configs/function_level.yaml")
    cfg = load_config(cfg_path)
    cfg["seed"] = args.seed
    mode = args.mode
    if mode == "auto":
        mode = "A" if mode_a_available() else "B"
    if mode == "A":
        stats = build_from_raw(cfg, args.label_set)
    else:
        stats = _build_mode_b(cfg, args, args.label_set)
    print(json.dumps(stats["splits"], indent=2))


if __name__ == "__main__":
    main()
