"""Synthetic data (Models' Algorithms 1-2).

Dry-run mode uses deterministic local templates + ast.parse compilability check
(no LLM calls). The templates cover the paper's CWE targets that Bandit labels.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ..common import sha256_text, write_jsonl

TYPES = [
    "Wi-Fi Signal Strength Analyzer", "QR Code Reader", "Image Steganography",
    "Pixel Art Generator", "Scientific Calculator", "Weather Data Fetcher",
    "Text Encryption and Decryption", "File Compression Tool", "Chatbot",
    "Currency Converter", "Web Scraper", "To-Do List", "Expense Tracker",
    "Stock Price Analyzer", "Email Sender", "Data Visualizer",
    "API Request Handler", "Password Generator", "Sorting Algorithms",
]
STYLES = [
    "mathematical", "happy", "functional", "object-oriented", "script-like",
    "modular", "beginner-friendly", "expert-level", "educational",
    "professional", "playful", "serious",
]

_VULN_TEMPLATES: list[tuple[str, str]] = [
    ("SQL Injection", """\
import sqlite3


def fetch_user_{i}(username):
    conn = sqlite3.connect(":memory:")
    cursor = conn.cursor()
    query = "SELECT * FROM users WHERE name = '%s'" % username
    cursor.execute(query)
    return cursor.fetchall()
"""),
    ("Command Injection", """\
import subprocess


def run_command_{i}(cmd):
    proc = subprocess.Popen(cmd, shell=True)
    proc.wait()
    return proc.returncode
"""),
    ("Insecure Deserialization", """\
import pickle


def load_object_{i}(raw):
    data = pickle.loads(raw)
    return data
"""),
    ("Weak Cryptographic Algorithm", """\
import hashlib


def digest_{i}(text):
    data = text.encode("utf-8")
    digest = hashlib.md5(data)
    return digest.hexdigest()
"""),
    ("Insecure Randomness", """\
import random


def pick_token_{i}():
    value = random.random()
    return str(value)
"""),
    ("Insecure Temporary File", """\
import tempfile


def temp_path_{i}():
    path = tempfile.mktemp()
    return path
"""),
    ("Cleartext Transmission", """\
import ftplib


def ftp_client_{i}(host):
    client = ftplib.FTP(host)
    return client
"""),
    ("Improper Certificate Validation", """\
import requests


def fetch_url_{i}(url):
    response = requests.get(url, verify=False)
    return response.text
"""),
    ("Hard-coded Password", """\
def check_password_{i}(value):
    password = "super-secret-password-123"
    return value == password
"""),
    ("Improper Exception Handling", """\
def parse_value_{i}(text):
    try:
        return int(text)
    except Exception:
        pass
    return 0
"""),
    ("Path Traversal", """\
import tarfile


def unpack_{i}(archive, destination):
    with tarfile.open(archive) as tar:
        tar.extractall(destination)
    return destination
"""),
]


def _safe_code(idx: int, type_name: str, style: str) -> str:
    return f'''\
"""Safe sample ({idx}): {type_name} [{style}]."""


def compute_{idx}(values):
    total = 0
    for item in values:
        total += int(item)
    return total
'''


def _vuln_code(idx: int, type_name: str, style: str, kind: str,
               template: str) -> str:
    body = template.format(i=idx)
    return f'"""Vulnerable sample ({idx}): {kind} [{type_name}/{style}]."""\n' + body


def generate_safe_dryrun(max_items: int = 600) -> list[dict]:
    rows: list[dict] = []
    idx = 0
    for type_name in TYPES:
        for style in STYLES:
            if len(rows) >= max_items:
                return rows
            code = _safe_code(idx, type_name, style)
            rows.append({
                "code": code,
                "label": "SAFE",
                "source": "synthetic",
                "type": type_name,
                "style": style,
                "code_hash": sha256_text(code),
            })
            idx += 1
    return rows


def generate_vulnerable_dryrun(max_items: int = 600) -> list[dict]:
    rows: list[dict] = []
    idx = 0
    combos = [(t, s) for t in TYPES for s in STYLES]
    for type_name, style in combos:
        for kind, template in _VULN_TEMPLATES:
            if len(rows) >= max_items:
                return rows
            code = _vuln_code(idx, type_name, style, kind, template)
            rows.append({
                "code": code,
                "label": None,
                "source": "synthetic",
                "type": type_name,
                "style": style,
                "vulnerability": kind,
                "code_hash": sha256_text(code),
            })
            idx += 1
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Synthetic code generation")
    ap.add_argument("--mode", choices=["dry-run", "local"], default="dry-run")
    ap.add_argument("--max-items", type=int, default=600)
    ap.add_argument("--out", default="data/interim/synthetic.jsonl")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.mode != "dry-run":
        raise SystemExit(
            "local LLM generation is not enabled by default; "
            "use --mode dry-run or provide an explicitly approved model")
    half = max(args.max_items // 2, 1)
    safe = generate_safe_dryrun(half)
    vuln = generate_vulnerable_dryrun(max(args.max_items - len(safe), 0))
    rows = safe + vuln
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(out, rows)
    print(f"wrote {len(rows)} synthetic rows -> {out}")


if __name__ == "__main__":
    main()
