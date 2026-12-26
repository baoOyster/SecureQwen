"""Mode-A loader: official PythonVulnDB files (CSV / JSONL / Parquet)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ..common import sha256_text


def _first_present(cols: list[str], *candidates: str) -> str | None:
    lower = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand in lower:
            return lower[cand]
    return None


def _rows_from_frame(df: pd.DataFrame) -> list[dict]:
    cols = list(df.columns)
    code_col = _first_present(cols, "code", "snippet", "function", "source_code")
    label_col = _first_present(cols, "label", "cwe", "vulnerability")
    split_col = _first_present(cols, "split", "split_hint")
    if code_col is None:
        raise ValueError(f"missing required 'code' column (got {cols})")
    rows = []
    for rec in df.to_dict(orient="records"):
        code = rec.get(code_col)
        if code is None or (isinstance(code, float) and pd.isna(code)):
            continue
        code = str(code)
        split_hint = rec.get(split_col) if split_col else None
        if isinstance(split_hint, float) and pd.isna(split_hint):
            split_hint = None
        rows.append({
            "code": code,
            "label": None if rec.get(label_col) is None else str(rec.get(label_col)),
            "split_hint": None if split_hint in (None, "") else str(split_hint),
            "source": "official",
            "code_hash": sha256_text(code),
        })
    return rows


def load_official_file(path: str | Path) -> list[dict]:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return _rows_from_frame(pd.read_csv(path))
    if suffix in (".jsonl", ".ndjson"):
        rows = []
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                code = rec.get("code", rec.get("snippet"))
                if code is None:
                    raise ValueError(f"missing required 'code' field in {path}")
                label = rec.get("label", rec.get("cwe"))
                split = rec.get("split", rec.get("split_hint"))
                rows.append({
                    "code": str(code),
                    "label": None if label is None else str(label),
                    "split_hint": None if split in (None, "") else str(split),
                    "source": "official",
                    "code_hash": sha256_text(str(code)),
                })
        return rows
    if suffix in (".parquet", ".pq"):
        return _rows_from_frame(pd.read_parquet(path))
    raise ValueError(f"unsupported official data format: {path.suffix}")
