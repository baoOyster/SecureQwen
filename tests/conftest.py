"""Shared pytest fixtures: deterministic tiny tokenizer/config without network."""
from __future__ import annotations

import pytest


@pytest.fixture(scope="session")
def qwen_tokenizer():
    """Real Qwen2 tokenizer (CodeQwen1.5). Skips if offline and not cached."""
    from transformers import AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained("Qwen/CodeQwen1.5-7B")
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"Qwen tokenizer unavailable (offline?): {exc}")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return tok
