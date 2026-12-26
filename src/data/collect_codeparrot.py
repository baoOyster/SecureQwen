"""Collect Python files from codeparrot/github-code-clean (shard or stream)."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from ..common import get_logger, write_jsonl

logger = get_logger("collect_codeparrot")

DATASET = "codeparrot/github-code-clean"
BASE_URL = "https://huggingface.co/datasets/codeparrot/github-code-clean/resolve/main"
NUM_SHARDS = 880
PYTHON_EXTENSIONS = (".py", ".py3", ".pyw", ".pyi")


def _shard_files(start_shard: int = 0, max_shards: int | None = None) -> list[str]:
    """Direct parquet shard URLs (the repo's loading script is deprecated in
    datasets>=5, so always stream raw parquet files instead)."""
    end = NUM_SHARDS if max_shards is None else min(start_shard + max_shards, NUM_SHARDS)
    return [
        f"{BASE_URL}/data/train-{i:05d}-of-{NUM_SHARDS:05d}.parquet"
        for i in range(start_shard, end)
    ]


def _language_from_path(path: str | None) -> str | None:
    if not isinstance(path, str):
        return None
    return "python" if path.lower().endswith(PYTHON_EXTENSIONS) else None


def collect(mode: str = "shard", max_files: int = 2000,
            max_shards: int = 1, start_shard: int = 0,
            out: str | Path = "data/interim/codeparrot_files.jsonl") -> int:
    """Stream parquet shards, keep rows with language == python, write JSONL."""
    from datasets import load_dataset

    urls = _shard_files(
        start_shard=start_shard,
        max_shards=max_shards if mode == "shard" else None,
    )
    ds = load_dataset("parquet", data_files={"train": urls}, split="train",
                      streaming=True)

    rows: list[dict] = []
    seen = 0
    for rec in ds:
        seen += 1
        # Raw parquet rows have no `language` column; derive it from `path`.
        lang = rec.get("language") or _language_from_path(rec.get("path"))
        if lang is None or str(lang).lower() != "python":
            continue
        code = rec.get("code")
        if not isinstance(code, str) or not code.strip():
            continue
        rows.append({
            "code": code,
            "file_id": rec.get("path") or rec.get("repo_name") or f"row-{seen}",
            "repo_name": rec.get("repo_name"),
            "source": "codeparrot",
            "language": "python",
        })
        if len(rows) >= max_files:
            break
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(out, rows)
    logger.info("collected %d python files (scanned %d rows, mode=%s) -> %s",
                len(rows), seen, mode, out)
    return len(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Collect CodeParrot Python files")
    ap.add_argument("--mode", choices=["shard", "stream"], default="shard")
    ap.add_argument("--max-shards", type=int, default=1)
    ap.add_argument("--start-shard", type=int, default=0)
    ap.add_argument("--max-files", type=int, default=2000)
    ap.add_argument("--out", default="data/interim/codeparrot_files.jsonl")
    args = ap.parse_args()
    n = collect(mode=args.mode, max_files=args.max_files,
                max_shards=args.max_shards, start_shard=args.start_shard,
                out=args.out)
    print(f"collected {n} files -> {args.out}")


if __name__ == "__main__":
    main()
