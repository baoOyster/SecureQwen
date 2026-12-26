"""VUDENC dataset loader (paper Table 14; optional stage)."""
from __future__ import annotations

from pathlib import Path

from ..common import sha256_text
from .labels import VUDENC_TYPES
from .load_official import load_official_file


def load_vudenc(local_dir: str | Path = "data/raw/vudenc") -> list[dict]:
    """Load per-type VUDENC rows from JSONL/CSV/Parquet files under local_dir.

    Labels are inferred from a `label`/`type` column or the parent directory
    name matching one of VUDENC_TYPES. Missing dataset raises a clear error;
    the upstream repo is LauraWartschinski/VulnerabilityDetection.
    """
    root = Path(local_dir)
    if not root.exists():
        raise FileNotFoundError(
            f"VUDENC dataset missing at {root}; clone "
            "https://github.com/LauraWartschinski/VulnerabilityDetection")
    rows: list[dict] = []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in (".jsonl", ".csv", ".parquet"):
            continue
        for row in load_official_file(path):
            label = row.get("label")
            if label not in VUDENC_TYPES:
                parent = path.parent.name
                if parent in VUDENC_TYPES:
                    label = parent
            row["label"] = label
            row["source"] = "vudenc"
            row["code_hash"] = row.get("code_hash") or sha256_text(row["code"])
            rows.append(row)
    return rows
