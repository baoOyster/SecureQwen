"""Tokenization utilities.

- Tokenize code with the real Qwen2 tokenizer at max_length=2048 (Tables
  5/6/10/11 cap at 2048; NOT the model's 65536 context ceiling).
- append_eos: explicitly append EOS before padding so the pooled position is
  the true last code token (Qwen2ForSequenceClassification pools at the last
  non-pad position; with padding_side=left + EOS appended, that index is
  deterministic for every row).
- Compute token-length statistics matching Tables 5/6/10/11 columns
  (total/mean/std/min/max per label).
- Dynamic padding via DataCollatorWithPadding for training efficiency.
"""
from __future__ import annotations

import numpy as np
from transformers import DataCollatorWithPadding

from ..common import get_logger

logger = get_logger("tokenization")


def tokenize_dataset(rows: list[dict], tokenizer, cfg: dict, label_field: str = "label"):
    """Tokenize rows -> HF Dataset with input_ids/attention_mask/labels."""
    from datasets import Dataset

    label2id = {lab: i for i, lab in enumerate(_label_list(cfg))}
    max_length = cfg["tokenizer"]["max_length"]
    append_eos = cfg["tokenizer"].get("append_eos", True)
    eos_id = tokenizer.eos_token_id

    texts = [r["code"] for r in rows]
    enc = tokenizer(
        texts,
        truncation=True,
        max_length=max_length,
        add_special_tokens=False,   # Qwen adds none by default; EOS handled below
    )
    labels = []
    skipped = 0
    new_ids, new_mask = [], []
    for row, ids, mask in zip(rows, enc["input_ids"], enc["attention_mask"]):
        lab = label2id.get(row[label_field])
        if lab is None:
            skipped += 1
            labels.append(-100)
            continue
        labels.append(lab)
        if append_eos and len(ids) < max_length:
            # explicit EOS before padding; keep mask in sync
            ids = ids + [eos_id]
            mask = mask + [1]
        elif append_eos and len(ids) >= max_length:
            # truncated: force the last token to be EOS
            ids = ids[: max_length - 1] + [eos_id]
            mask = mask[: max_length]
        new_ids.append(ids)
        new_mask.append(mask)
    enc["input_ids"] = new_ids
    enc["attention_mask"] = new_mask
    if skipped:
        logger.warning("skipped %d rows with labels outside the label set", skipped)
    ds = Dataset.from_dict({
        "input_ids": enc["input_ids"],
        "attention_mask": enc["attention_mask"],
        "labels": labels,
    })
    return ds, label2id


def _label_list(cfg: dict) -> list[str]:
    from ..data.labels import LABEL_SETS

    return LABEL_SETS[cfg["label_set"]]


def data_collator(tokenizer):
    """Dynamic padding collator (efficiency: pad per batch, not per dataset)."""
    return DataCollatorWithPadding(tokenizer=tokenizer)


def token_length_stats(rows: list[dict], tokenizer, cfg: dict,
                       label_field: str = "label") -> dict:
    """Per-label token stats: total/mean/std/min/max (Tables 5/6/10/11 format)."""
    stats: dict[str, dict] = {}
    by_label: dict[str, list[int]] = {}
    max_length = cfg["tokenizer"]["max_length"]
    for row in rows:
        ids = tokenizer(row["code"], add_special_tokens=False)["input_ids"]
        n = min(len(ids), max_length)
        by_label.setdefault(row[label_field], []).append(n)
    for lab, lens in sorted(by_label.items()):
        arr = np.asarray(lens, dtype=np.float64)
        stats[lab] = {
            "tokens": int(arr.sum()),
            "mean": float(arr.mean()),
            "std": float(arr.std()),
            "min": int(arr.min()),
            "max": int(arr.max()),
            "count": int(arr.size),
        }
    return stats
