"""Mode A loader tests: CSV/JSONL/Parquet with code+label(+split)."""
from __future__ import annotations

import pandas as pd
import pytest

from src.data.load_official import load_official_file


def test_csv_basic(tmp_path):
    df = pd.DataFrame({
        "code": ["def f():\n    return 1", "def g():\n    return 2"],
        "label": ["SAFE", "CWE-78"],
        "split": ["train", "test"],
    })
    p = tmp_path / "official.csv"
    df.to_csv(p, index=False)
    rows = load_official_file(p)
    assert len(rows) == 2
    assert rows[0]["label"] == "SAFE" and rows[1]["label"] == "CWE-78"
    assert rows[0]["split_hint"] == "train"
    assert rows[0]["source"] == "official"
    assert len(rows[0]["code_hash"]) == 64


def test_jsonl_roundtrip(tmp_path):
    p = tmp_path / "official.jsonl"
    with open(p, "w", encoding="utf-8") as f:
        f.write('{"code": "a = 1\\n", "label": "SAFE"}\n')
        f.write('{"code": "b = 2\\n", "label": "CWE-22"}\n')
    rows = load_official_file(p)
    assert len(rows) == 2
    assert {r["label"] for r in rows} == {"SAFE", "CWE-22"}
    assert all(r["split_hint"] is None for r in rows)


def test_parquet(tmp_path):
    df = pd.DataFrame({"snippet": ["x = 1"], "cwe": ["CWE-89"]})
    p = tmp_path / "official.parquet"
    df.to_parquet(p)
    rows = load_official_file(p)
    assert len(rows) == 1
    assert rows[0]["label"] == "CWE-89"
    assert rows[0]["code"] == "x = 1"


def test_missing_columns_raises(tmp_path):
    df = pd.DataFrame({"foo": [1], "bar": [2]})
    p = tmp_path / "bad.csv"
    df.to_csv(p, index=False)
    with pytest.raises(ValueError, match="code"):
        load_official_file(p)
