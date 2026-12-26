"""Optional GitHub scraping using targeted keywords (needs GITHUB_TOKEN)."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import requests

from ..common import get_logger, write_jsonl

logger = get_logger("scrape_github")

KEYWORDS = ["security", "vulnerability", "exploit", "patch"]
SEARCH_URL = "https://api.github.com/search/code"


def collect(max_files_per_keyword: int = 100,
            keywords: list[str] | None = None,
            out: str | Path = "data/interim/github_files.jsonl") -> int:
    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        logger.warning("GITHUB_TOKEN missing; skipping GitHub scraping")
        return 0
    headers = {"Authorization": f"Bearer {token}",
               "Accept": "application/vnd.github+json"}
    rows: list[dict] = []
    for kw in keywords or KEYWORDS:
        params = {"q": f"{kw} language:python", "per_page": min(max_files_per_keyword, 100)}
        try:
            resp = requests.get(SEARCH_URL, headers=headers, params=params,
                                timeout=30)
            resp.raise_for_status()
            items = resp.json().get("items", [])
        except Exception as exc:  # noqa: BLE001
            logger.warning("github search failed for %s: %s", kw, exc)
            continue
        for item in items[:max_files_per_keyword]:
            raw_url = item.get("html_url", "").replace(
                "github.com", "raw.githubusercontent.com").replace("/blob/", "/")
            if not raw_url:
                continue
            try:
                code = requests.get(raw_url, headers=headers, timeout=30).text
            except Exception:  # noqa: BLE001
                continue
            rows.append({
                "code": code,
                "file_id": item.get("path"),
                "repo_name": (item.get("repository") or {}).get("full_name"),
                "keyword": kw,
                "source": "github",
                "language": "python",
            })
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(out, rows)
    logger.info("scraped %d github files -> %s", len(rows), out)
    return len(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Scrape GitHub Python files")
    ap.add_argument("--max-files-per-keyword", type=int, default=100)
    ap.add_argument("--out", default="data/interim/github_files.jsonl")
    args = ap.parse_args()
    n = collect(max_files_per_keyword=args.max_files_per_keyword, out=args.out)
    print(f"scraped {n} files -> {args.out}")


if __name__ == "__main__":
    main()
