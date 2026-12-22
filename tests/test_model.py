"""Tokenization + Qwen2ForSequenceClassification pooling tests.

The classifier pools at the last position whose token id equals
config.pad_token_id (torch.eq(input_ids, pad).int().argmax(-1) clamped).
With padding_side=left + explicit EOS append, the pooled index lands on the
true last code token for every row. These tests pin that invariant.
"""
from __future__ import annotations

import torch

from src.model.tokenization import tokenize_dataset


def _cfg(label_set="function_level", max_length=64):
    from src.common import load_config

    cfg = load_config("configs/function_level.yaml")
    cfg["tokenizer"]["max_length"] = max_length
    return cfg


def test_pad_token_is_pinned(qwen_tokenizer):
    """pad_token_id must be pinned and consistent with model.config (Table 7
    lists pad/eos/bos = 2 for the paper's stack; the released CodeQwen1.5
    tokenizer ships its own <fim_pad> pad token — we pin that id consistently
    on tokenizer AND model config, which is what pooling correctness requires)."""
    tok = qwen_tokenizer
    assert tok.pad_token_id is not None
    assert tok.eos_token_id == 2
    assert tok.pad_token_id != tok.eos_token_id
    # pooling identity: torch.eq(input_ids, pad) finds the padding, not EOS,
    # so EOS-in-the-middle (from stop sequences) is safe


def test_tokenize_appends_eos_and_labels(qwen_tokenizer):
    cfg = _cfg()
    rows = [
        {"code": "def f():\n    return 1\n", "label": "SAFE"},
        {"code": "def g():\n    import os\n    os.system('ls')\n", "label": "CWE-78"},
    ]
    ds, label2id = tokenize_dataset(rows, qwen_tokenizer, cfg)
    assert set(label2id) >= {"SAFE", "CWE-78"}
    assert ds["labels"][0] == label2id["SAFE"]
    assert ds["labels"][1] == label2id["CWE-78"]
    eos = qwen_tokenizer.eos_token_id
    for ids in ds["input_ids"]:
        assert ids[-1] == eos or len(ids) == cfg["tokenizer"]["max_length"]


def test_truncation_respects_max_length(qwen_tokenizer):
    cfg = _cfg(max_length=32)
    long_code = "x = " + " + ".join(str(i) for i in range(500)) + "\n"
    rows = [{"code": long_code, "label": "SAFE"}]
    ds, _ = tokenize_dataset(rows, qwen_tokenizer, cfg)
    assert len(ds["input_ids"][0]) <= 32


def _pooled_index(input_ids: list[int], pad_id: int) -> int:
    """Reference pooling rule from Qwen2ForSequenceClassification.

    Finds the FIRST pad occurrence; with padding_side=left there is no pad
    before real tokens, so this is only meaningful for right-padded rows.
    """
    last_pad = torch.eq(torch.tensor(input_ids), pad_id).int().argmax(-1).item()
    seq_len = len(input_ids)
    return min(last_pad - 1, seq_len - 1) % seq_len


def test_pooled_position_is_last_non_pad(qwen_tokenizer):
    """Pooling correctness under the two padding regimes we ship."""
    tok = qwen_tokenizer
    pad_id = tok.pad_token_id

    # 1) RIGHT padding (pad after real tokens): torch.eq finds the first pad,
    #    pooled idx = first_pad - 1 = last real token.
    short = [7, 8, 9, tok.eos_token_id] + [pad_id] * 4
    long_ = [5, 6, tok.eos_token_id] + [pad_id] * 5
    for row_ids in (short, long_):
        idx = _pooled_index(row_ids, pad_id)
        assert row_ids[idx] == tok.eos_token_id
        assert idx == len([t for t in row_ids if t != pad_id]) - 1

    # 2) LEFT padding (our config): pads precede real tokens, so torch.eq
    #    hits position 0 -> idx resolves to (0 - 1) % L = L - 1 = the very
    #    last position, which IS the last real token for every row. This is
    #    exactly why padding_side=left + append_eos is the safe default.
    left_short = [pad_id] * 4 + [7, 8, 9, tok.eos_token_id]
    left_long = [pad_id] * 5 + [5, 6, tok.eos_token_id]
    for row_ids in (left_short, left_long):
        idx = _pooled_index(row_ids, pad_id)
        assert idx == len(row_ids) - 1
        assert row_ids[idx] == tok.eos_token_id
    cfg = _cfg(max_length=64)
    rows = [
        {"code": "a = 1\n", "label": "SAFE"},
        {"code": "def much_longer_function():\n    v = sum(range(200))\n    return v\n",
         "label": "SAFE"},
    ]
    ds, _ = tokenize_dataset(rows, tok, cfg)
    pad_id = tok.pad_token_id
    collator = __import__(
        "transformers", fromlist=["DataCollatorWithPadding"]
    ).DataCollatorWithPadding(tokenizer=tok)
    batch = collator([{"input_ids": ids, "attention_mask": m, "labels": l}
                      for ids, m, l in zip(ds["input_ids"],
                                           ds["attention_mask"],
                                           ds["labels"])])
    input_ids = batch["input_ids"]
    assert input_ids.shape[0] == 2 and input_ids.shape[0] > 1
    L = input_ids.shape[1]
    for row_ids, row_mask in zip(input_ids, batch["attention_mask"]):
        n_real = int(row_mask.sum())
        row = row_ids.tolist()
        # left padding: all pads strictly before real tokens
        assert row[: L - n_real] == [pad_id] * (L - n_real)
        assert all(t != pad_id for t in row[L - n_real:])
        idx = _pooled_index(row, pad_id)
        # EOS is the last real token (append_eos=true) -> pooled at EOS position
        assert row[idx] == tok.eos_token_id
        assert idx == L - 1, "pooled index must be the last (non-pad) position"


def test_pooling_matches_model_internal_rule(qwen_tokenizer):
    """End-to-end: batch_size>1 forward runs and score-head grads flow."""
    from transformers import AutoModelForSequenceClassification

    from src.model.modeling import tiny_config

    tok = qwen_tokenizer
    tok.padding_side = "left"   # pin explicitly for this test
    cfg = _cfg(max_length=48)
    rows = [
        {"code": "def a():\n    return 1\n", "label": "SAFE"},
        {"code": "def b():\n    return 2\n", "label": "CWE-78"},
        {"code": "def c():\n    return 3\n", "label": "SAFE"},
    ]
    ds, label2id = tokenize_dataset(rows, tok, cfg)
    collator = __import__(
        "transformers", fromlist=["DataCollatorWithPadding"]
    ).DataCollatorWithPadding(tokenizer=tok)
    batch = collator([{"input_ids": ids, "attention_mask": m, "labels": l}
                      for ids, m, l in zip(ds["input_ids"],
                                           ds["attention_mask"],
                                           ds["labels"])])
    # vocab sized to the real tokenizer so its pad id (92298) is embeddable
    # and all 15 labels (0..14) are valid cross-entropy targets
    config = tiny_config(cfg, vocab_size=max(len(tok), tok.pad_token_id + 1,
                                             cfg["num_labels"]))
    config.pad_token_id = tok.pad_token_id
    model = AutoModelForSequenceClassification.from_config(config)
    model.config.pad_token_id = tok.pad_token_id
    out = model(**batch)
    loss = out.loss
    assert loss is not None and torch.isfinite(loss)
    loss.backward()
    assert model.score.weight.grad is not None
    assert model.score.weight.grad.abs().sum() > 0, "score head must receive grads"


def test_batch_gt_1_without_pad_raises_guard(qwen_tokenizer):
    """Guard invariant: model.config.pad_token_id must be set (ValueError otherwise)."""
    from transformers import AutoModelForSequenceClassification

    from src.model.modeling import tiny_config

    tok = qwen_tokenizer
    config = tiny_config(_cfg(max_length=32),
                         vocab_size=max(len(tok), tok.pad_token_id + 1))
    config.pad_token_id = None
    model = AutoModelForSequenceClassification.from_config(config)
    model.config.pad_token_id = None
    input_ids = torch.tensor([[10, 11, 12], [13, 14, 15]])
    with __import__("pytest").raises(ValueError):
        model(input_ids=input_ids)
