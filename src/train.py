"""Training script (Table 7 config + hardware adaptation).

Logs loss and grad_norm at logging_steps intervals to metrics.jsonl for
Figures 6/8-style curves. Checkpoints under checkpoints/<task>/<run>/ with
resume support (Resume training from Trainer with resume_from_checkpoint).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
from transformers import Trainer, TrainingArguments
from transformers.trainer_callback import TrainerCallback as _TrainerCallback

from .common import get_logger, load_config, read_jsonl, set_seed, write_json
from .data.labels import LABEL_SETS
from .model.modeling import build_model, build_tokenizer
from .model.tokenization import data_collator, tokenize_dataset

logger = get_logger("train", log_file="logs/train.log")


def _resolve_world_size() -> int:
    env = os.environ.get("WORLD_SIZE")
    try:
        return max(int(env), 1) if env else 1
    except ValueError:
        return 1


def _resolve_accum(cfg: dict) -> int:
    """Gradient accumulation so that per_device*accum*world == target total bs.

    Table 7: total train bs 32 (function) / 16 (source) on 16 GPUs; the paper
    lists per-device bs 4 with 16 GPUs (=64) while reporting total 32 — an
    internal inconsistency we resolve toward the reported total (see
    DEVIATIONS.md).
    """
    train_cfg = cfg["train"]
    total_target = cfg.get("total_train_batch_size", 32)
    per_device = train_cfg["per_device_train_batch_size"]
    world = _resolve_world_size()
    denom = max(per_device * world, 1)
    accum = max(int(round(total_target / denom)), 1)
    logger.info(
        "batch geometry: per_device=%d accum=%d world=%d -> effective %d (target %d)",
        per_device, accum, world, per_device * accum * world, total_target,
    )
    return accum


def _dataloader_pin_memory(cfg: dict):
    return not cfg["model"].get("size", "full") == "tiny"


def build_training_args(cfg: dict, out_dir: Path, steps_override: int | None = None,
                        processed_dir: str | None = None) -> TrainingArguments:
    t = cfg["train"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = bool(t.get("bf16")) and device == "cuda"
    use_fp16 = bool(t.get("fp16")) and device == "cuda"
    accum = _resolve_accum(cfg)
    max_steps = steps_override if steps_override and steps_override > 0 else -1
    # transformers 5.x removed warmup_ratio; convert to warmup_steps.
    # Without max_steps the total is epochs*ceil(len(train)/eff_bs) — Trainer
    # recomputes it, but warmup needs a concrete number here, so estimate
    # from the actual dataset when available (processed_dir fallback: config).
    if max_steps and max_steps > 0:
        planned_steps = max_steps
    else:
        processed = processed_dir or str(Path(cfg["paths"]["processed"]) / cfg["label_set"])
        train_path = Path(processed) / "train.jsonl"
        n_train = sum(1 for _ in open(train_path, encoding="utf-8")) if train_path.exists() else 0
        per_device = t["per_device_train_batch_size"]
        steps_per_epoch = max((n_train + per_device * accum - 1) // (per_device * accum), 1)
        planned_steps = max(int(t["epochs"]) * steps_per_epoch, 1)
    warmup_steps = max(int(t["warmup_ratio"] * planned_steps), 0)
    # short runs (smoke): log every step so curves are non-empty
    logging_steps = 1 if planned_steps <= 10 else t["logging_steps"]
    args = TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=float(t["epochs"]),
        max_steps=max_steps,
        learning_rate=t["learning_rate"],
        per_device_train_batch_size=t["per_device_train_batch_size"],
        per_device_eval_batch_size=t["per_device_eval_batch_size"],
        gradient_accumulation_steps=accum,
        optim="adamw_torch" if device == "cpu" else "adamw_torch_fused",
        weight_decay=t["weight_decay"],
        max_grad_norm=t["max_grad_norm"],
        lr_scheduler_type=t["lr_scheduler_type"],
        warmup_steps=warmup_steps,
        bf16=use_bf16,
        fp16=use_fp16,
        seed=cfg["seed"],
        data_seed=cfg["seed"],
        logging_steps=logging_steps,
        save_steps=t["save_steps"],
        save_total_limit=2,
        eval_strategy="no",
        save_strategy="steps",
        dataloader_num_workers=t["dataloader_num_workers"],
        dataloader_pin_memory=False,
        gradient_checkpointing=t.get("gradient_checkpointing", False),
        report_to=[],
        disable_tqdm=False,
    )
    return args


class MetricsLogger(_TrainerCallback):
    """Capture loss/grad_norm from Trainer logs into metrics.jsonl (Fig. 6/8)."""

    def __init__(self, out_dir: Path):
        self.path = out_dir / "metrics.jsonl"
        self.t0 = time.time()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        row = {
            "step": state.global_step,
            "wall_time_s": round(time.time() - self.t0, 2),
            **{k: v for k, v in logs.items() if isinstance(v, (int, float))},
        }
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        control.should_evaluate = False
        return control


def train(cfg_path: str, max_steps: int | None = None,
          processed_dir: str | None = None) -> Path:
    cfg = load_config(cfg_path)
    set_seed(cfg["seed"])
    task = cfg["task"]
    run_dir = Path(cfg["paths"]["checkpoints"]) / task / "run"
    run_dir.mkdir(parents=True, exist_ok=True)

    size = cfg["model"].get("size", "full")
    tuning = cfg["model"].get("tuning", "full")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    banner = (
        f"=== TRAIN MODE: model_size={size} tuning={tuning} device={device} ==="
    )
    if size == "tiny":
        banner += " [verification model — NOT the paper backbone]"
    if tuning in ("lora", "qlora"):
        banner += " [adapter training — NOT full fine-tune]"
    print("\n" + banner + "\n")
    logger.info(banner)

    tokenizer = build_tokenizer(cfg)
    model = build_model(cfg, tokenizer)

    processed_dir = processed_dir or str(
        Path(cfg["paths"]["processed"]) / cfg["label_set"])
    train_rows = read_jsonl(Path(processed_dir) / "train.jsonl")
    val_rows_path = Path(processed_dir) / "val.jsonl"
    val_rows = read_jsonl(val_rows_path) if val_rows_path.exists() else []

    train_ds, label2id = tokenize_dataset(train_rows, tokenizer, cfg)
    val_ds, _ = tokenize_dataset(val_rows, tokenizer, cfg) if val_rows else (None, label2id)
    # Sync label maps into the model config
    model.config.label2id = label2id
    model.config.id2label = {i: l for l, i in label2id.items()}

    args = build_training_args(cfg, run_dir, steps_override=max_steps,
                               processed_dir=processed_dir)
    metrics_cb = MetricsLogger(run_dir)
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=data_collator(tokenizer),
        callbacks=[metrics_cb],
    )
    # Resume: Trainer auto-detects the last checkpoint via checkpoints dir
    resume = trainer.state.best_model_checkpoint if trainer.state else None
    ckpts = sorted(run_dir.glob("checkpoint-*"),
                   key=lambda p: int(p.name.split("-")[-1]))
    resume_arg = ckpts[-1] if ckpts else None
    if resume_arg:
        logger.info("resuming from %s", resume_arg)
    trainer.train(resume_from_checkpoint=str(resume_arg) if resume_arg else None)

    final_dir = run_dir / "final"
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    write_json(run_dir / "run_config.json", {
        "config_path": cfg.get("config_path"),
        "model_size": size, "tuning": tuning,
        "device": device, "torch": torch.__version__,
        "effective_train_batch": args.per_device_train_batch_size
        * args.gradient_accumulation_steps * _resolve_world_size(),
        "num_labels": cfg["num_labels"],
        "label2id": label2id,
        "max_steps": max_steps,
    })
    logger.info("training done -> %s", final_dir)
    return final_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="Train SecureQwen classifier")
    ap.add_argument("--config", default="configs/function_level.yaml")
    ap.add_argument("--max-steps", type=int, default=None,
                    help="cap steps (smoke tests); omit for full epochs")
    ap.add_argument("--processed-dir", default=None)
    args = ap.parse_args()
    train(args.config, max_steps=args.max_steps, processed_dir=args.processed_dir)


if __name__ == "__main__":
    main()
