"""Model construction and Table 7 verification.

Backbone: Qwen2ForSequenceClassification (AutoModelForSequenceClassification
with num_labels = 15 function-level / 13 source-level / 2 VUDENC).

CRITICAL (paper-relevant HF behavior): Qwen2ForSequenceClassification pools
the hidden state at the index of the LAST token whose input_id equals
config.pad_token_id (implemented as
torch.eq(input_ids, config.pad_token_id).int().argmax(-1) with a length
guard). If pad_token_id is None, batch_size > 1 raises ValueError. We pin
pad_token_id consistently on tokenizer AND model config and verify pooled
positions in tests (tests/test_model.py::test_pooled_positions).

Modes:
- model.size=tiny : random-init Qwen2Config (verification, CPU).
- model.size=full : pretrained Qwen/CodeQwen1.5-7B; tuning=full|lora|qlora.
"""
from __future__ import annotations

import os
from pathlib import Path

import torch
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from ..common import get_logger

logger = get_logger("modeling")


def build_tokenizer(cfg: dict):
    tok_cfg = cfg["tokenizer"]
    tok = AutoTokenizer.from_pretrained(tok_cfg["name"])
    eos_id = tok.eos_token_id
    # Qwen2's "<|endoftext|>" (id 2 in CodeQwen1.5) serves as pad; verified
    # and logged so pooling behavior is deterministic (see test_pooled_positions).
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
        logger.info("tokenizer pad_token missing; set pad=eos (id=%s)", eos_id)
    tok.padding_side = tok_cfg.get("padding_side", "left")
    return tok


def tiny_config(cfg: dict, vocab_size: int | None = None):
    """Tiny verification config on the Qwen2 code path.

    vocab_size can be raised to the real tokenizer length so the SAME
    tokenizer (including its <fim_pad> pad id) works in tests/verification,
    matching the full model's setup.
    """
    tiny = cfg["model"]["tiny"]
    from transformers import Qwen2Config

    effective_vocab = vocab_size or tiny["vocab_size"]
    # embeddings must cover every special id the tokenizer may emit
    return Qwen2Config(
        num_labels=cfg.get("num_labels", 2),
        vocab_size=effective_vocab,
        hidden_size=tiny["hidden_size"],
        intermediate_size=tiny["intermediate_size"],
        num_hidden_layers=tiny["num_hidden_layers"],
        num_attention_heads=tiny["num_attention_heads"],
        num_key_value_heads=tiny["num_key_value_heads"],
        max_position_embeddings=tiny["max_position_embeddings"],
        rope_theta=1_000_000,
        rms_norm_eps=1e-5,
        hidden_act="silu",
        tie_word_embeddings=False,
        pad_token_id=2,          # matches CodeQwen1.5 "<|endoftext|>"
        eos_token_id=2,
        bos_token_id=2,
    )


def build_model(cfg: dict, tokenizer=None):
    """Build Qwen2ForSequenceClassification per config; sets pad_token_id."""
    model_cfg = cfg["model"]
    num_labels = cfg["num_labels"]
    size = model_cfg.get("size", "full")

    if size == "tiny":
        # when the real tokenizer is used, vocab must cover its pad id
        vocab = None
        pad_id = 2
        if tokenizer is not None:
            pad_id = tokenizer.pad_token_id
            vocab = max(cfg["model"]["tiny"]["vocab_size"], pad_id + 1,
                        cfg["num_labels"])
        config = tiny_config(cfg, vocab_size=vocab)
        config.pad_token_id = pad_id
        model = AutoModelForSequenceClassification.from_config(config)
        # Random head must start near zero for stable smoke runs
        torch.nn.init.zeros_(model.score.weight)
        if model.score.bias is not None:
            torch.nn.init.zeros_(model.score.bias)
        model.config.pad_token_id = pad_id
        logger.info("built TINY verification model (%s labels)", num_labels)
        return model

    # Full pretrained backbone
    name = model_cfg["name"]
    config = AutoConfig.from_pretrained(name)
    config.num_labels = num_labels
    config.pad_token_id = tokenizer.pad_token_id if tokenizer is not None else 2
    tuning = model_cfg.get("tuning", "full")

    if tuning == "qlora":
        try:
            import bitsandbytes as bnb  # noqa: F401
        except ImportError:
            raise RuntimeError(
                "tuning=qlora requires bitsandbytes (Linux/Colab only). "
                "Use tuning=lora on this machine or qlora on Colab."
            )
        q = model_cfg["qlora"]
        model = AutoModelForSequenceClassification.from_pretrained(
            name,
            num_labels=num_labels,
            load_in_4bit=q["load_in_4bit"],
            bnb_4bit_quant_type=q["bnb_4bit_quant_type"],
            bnb_4bit_compute_dtype=getattr(torch, q["bnb_4bit_compute_dtype"]),
        )
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            name, num_labels=num_labels,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        )

    if tuning in ("lora", "qlora"):
        from peft import LoraConfig, get_peft_model

        lora_cfg = model_cfg["lora"]
        peft_cfg = LoraConfig(
            r=lora_cfg["r"],
            lora_alpha=lora_cfg["alpha"],
            lora_dropout=lora_cfg["dropout"],
            target_modules=lora_cfg["target_modules"],
            modules_to_save=lora_cfg["modules_to_save"],
            bias="none",
            task_type="SEQ_CLS",
        )
        model = get_peft_model(model, peft_cfg)
        model.print_trainable_parameters()
        logger.info("LoRA/QLoRA applied: r=%s alpha=%s targets=%s",
                    lora_cfg["r"], lora_cfg["alpha"], lora_cfg["target_modules"])

    if model_cfg.get("gradient_checkpointing", False) or tuning in ("lora", "qlora"):
        model.gradient_checkpointing_enable()
        logger.info("gradient checkpointing enabled")

    logger.info("built FULL model %s (%s, %s labels)", name, tuning, num_labels)
    return model


def verify_config(cfg: dict) -> dict:
    """Verify pretrained config fields against paper Table 7 (when offline for
    the full model, verifies the tiny config's shared fields instead)."""
    model_cfg = cfg["model"]
    expected = {
        "model_type": "qwen2",
        "num_hidden_layers": 32,
        "hidden_size": 4096,
        "intermediate_size": 13440,
        "num_key_value_heads": 4,
        "vocab_size": 92416,
        "max_position_embeddings": 65536,
        "rope_theta": 1_000_000,
        "rms_norm_eps": 1e-5,
        "hidden_act": "silu",
        "bos_token_id": 2,
        "eos_token_id": 2,
    }
    try:
        config = AutoConfig.from_pretrained(model_cfg["name"])
        source = model_cfg["name"]
    except Exception as exc:  # noqa: BLE001 - offline / not downloaded
        logger.warning("cannot load full config (%s); verifying tiny config", exc)
        config = tiny_config(cfg)
        source = "tiny-verification-config"
    report = {"source": source, "checks": {}}
    for key, want in expected.items():
        got = getattr(config, key, None)
        ok = (got == want) if not isinstance(want, float) else abs((got or 0) - want) < 1e-12
        report["checks"][key] = {"expected": want, "actual": got, "match": bool(ok)}
    n_mismatch = sum(1 for c in report["checks"].values() if not c["match"])
    logger.info("config verification vs Table 7: %d/%d fields match (%s)",
                len(expected) - n_mismatch, len(expected), source)
    return report


def save_model(model, tokenizer, out_dir: str | Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    if tokenizer is not None:
        tokenizer.save_pretrained(out_dir)
