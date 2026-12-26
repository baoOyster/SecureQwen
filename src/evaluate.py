"""Evaluation: per-class P/R/F1/support, accuracy, macro/weighted averages,
confusion matrix PNG + CSV, token-length stats — Tables 5/6/8/10/11/12 and
Figures 5/7 equivalents.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from transformers import AutoTokenizer, Trainer

from .common import get_logger, load_config, read_json, read_jsonl, set_seed, write_json
from .model.modeling import build_tokenizer, load_model_for_inference
from .model.tokenization import data_collator, tokenize_dataset, token_length_stats

logger = get_logger("evaluate", log_file="logs/evaluate.log")


def load_trained(cfg: dict, checkpoint: str | None):
    ckpt = Path(checkpoint or (
        Path(cfg["paths"]["checkpoints"]) / cfg["task"] / "run" / "final"))
    if not ckpt.exists():
        raise FileNotFoundError(
            f"no trained checkpoint at {ckpt}; run train.py first (smoke test "
            "writes to checkpoints/<task>/run/final)")
    try:
        tokenizer = AutoTokenizer.from_pretrained(str(ckpt), local_files_only=True)
    except Exception:  # noqa: BLE001 - adapter dirs may lack tokenizer files
        tokenizer = build_tokenizer(cfg)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = cfg["tokenizer"].get("padding_side", "left")
    model = load_model_for_inference(cfg, tokenizer, str(ckpt))
    return model, tokenizer


@torch.no_grad()
def predict(model, tokenizer, rows: list[dict], cfg: dict) -> np.ndarray:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    ds, label2id = tokenize_dataset(rows, tokenizer, cfg)
    trainer = Trainer(
        model=model,
        args=__import__("transformers").TrainingArguments(
            output_dir=str(Path(cfg["paths"]["outputs"]) / "tmp_eval"),
            per_device_eval_batch_size=cfg["train"]["per_device_eval_batch_size"],
            report_to=[],
            dataloader_pin_memory=False,
        ),
        data_collator=data_collator(tokenizer),
    )
    preds = trainer.predict(ds)
    return preds.predictions.argmax(axis=-1), label2id


def evaluate_split(rows: list[dict], model, tokenizer, cfg: dict,
                   split_name: str, out_dir: Path, checkpoint_dir: Path | None = None):
    labels_cfg = cfg["num_labels"]
    preds, label2id = predict(model, tokenizer, rows, cfg)
    id2label = {i: l for l, i in label2id.items()}
    y_true = [label2id[r["label"]] for r in rows if r["label"] in label2id]
    if len(y_true) != len(preds):
        logger.warning("%d/%d rows skipped (label outside label set)",
                       len(preds) - len(y_true), len(preds))
    acc = accuracy_score(y_true, preds[: len(y_true)])
    report = classification_report(
        y_true, preds[: len(y_true)],
        labels=list(range(labels_cfg)),
        target_names=[id2label[i] for i in range(labels_cfg)],
        output_dict=True, zero_division=0,
    )
    # CSV/JSON classification report
    pd.DataFrame(report).T.to_csv(out_dir / f"classification_report_{split_name}.csv")
    write_json(out_dir / f"classification_report_{split_name}.json", report)

    # Confusion matrix PNG + CSV (Figures 5/7)
    cm = confusion_matrix(y_true, preds[: len(y_true)], labels=list(range(labels_cfg)))
    pd.DataFrame(cm,
                 index=[id2label[i] for i in range(labels_cfg)],
                 columns=[id2label[i] for i in range(labels_cfg)]
                 ).to_csv(out_dir / f"confusion_matrix_{split_name}.csv")
    _plot_confusion(cm, [id2label[i] for i in range(labels_cfg)],
                    out_dir / f"confusion_matrix_{split_name}.png",
                    title=f"{cfg['task']} — {split_name} (acc={acc:.2f})")

    # Token-length stats table (Tables 5/6/10/11)
    if checkpoint_dir:
        stats = token_length_stats(rows, tokenizer, cfg)
        pd.DataFrame(stats).T.to_csv(out_dir / f"token_stats_{split_name}.csv")

    logger.info("[%s] accuracy=%.4f macro_f1=%.4f weighted_f1=%.4f",
                split_name, acc,
                report["macro avg"]["f1-score"],
                report["weighted avg"]["f1-score"])
    return {
        "accuracy": acc,
        "macro_f1": report["macro avg"]["f1-score"],
        "weighted_f1": report["weighted avg"]["f1-score"],
        "report": report,
        "support": int(len(y_true)),
    }


def _plot_confusion(cm: np.ndarray, names: list[str], path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(max(8, 0.55 * len(names)),
                                    max(7, 0.5 * len(names))))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=names, yticklabels=names, ax=ax,
                annot_kws={"size": 7})
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate trained model")
    ap.add_argument("--config", default="configs/function_level.yaml")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--processed-dir", default=None)
    args = ap.parse_args()
    evaluate_cli(args.config, checkpoint=args.checkpoint,
                 processed_dir=args.processed_dir)


def evaluate_cli(cfg_path: str, checkpoint: str | None = None,
                 processed_dir: str | None = None) -> dict:
    cfg = load_config(cfg_path)
    set_seed(cfg["seed"])
    out_dir = Path(cfg["paths"]["outputs"]) / cfg["task"]
    out_dir.mkdir(parents=True, exist_ok=True)
    processed_dir = processed_dir or str(
        Path(cfg["paths"]["processed"]) / cfg["label_set"])

    model, tokenizer = load_trained(cfg, checkpoint)
    test_rows = read_jsonl(Path(processed_dir) / "test.jsonl")
    result = evaluate_split(
        test_rows, model, tokenizer, cfg, "test", out_dir,
        checkpoint_dir=Path(checkpoint or (Path(cfg["paths"]["checkpoints"])
                                           / cfg["task"] / "run" / "final")),
    )
    write_json(out_dir / "eval_summary.json", result)
    return result


if __name__ == "__main__":
    main()
