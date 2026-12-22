"""Training-curve plots: loss and gradient norm vs steps (Figures 6/8)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_training_curves(metrics_path: str | Path, out_dir: str | Path) -> dict:
    """Plot loss and grad_norm from metrics.jsonl -> PNG. Returns artifact paths."""
    metrics_path = Path(metrics_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not metrics_path.exists():
        raise FileNotFoundError(f"no metrics at {metrics_path}")
    df = pd.read_json(metrics_path, lines=True)
    made = {}
    if "loss" in df.columns and df["loss"].notna().any():
        fig, ax = plt.subplots(figsize=(8, 4.5))
        sub = df[df["loss"].notna()]
        ax.plot(sub["step"], sub["loss"], marker="o", ms=3, lw=1)
        ax.set_xlabel("Step")
        ax.set_ylabel("Loss")
        ax.set_title("Training loss (Figure 6/8 analog)")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        p = out_dir / "training_loss.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        made["loss"] = p
    if "grad_norm" in df.columns and df["grad_norm"].notna().any():
        fig, ax = plt.subplots(figsize=(8, 4.5))
        sub = df[df["grad_norm"].notna()]
        ax.plot(sub["step"], sub["grad_norm"], marker="o", ms=3, lw=1,
                color="tab:orange")
        ax.set_xlabel("Step")
        ax.set_ylabel("Gradient norm")
        ax.set_title("Gradient norm (Figure 6/8 analog)")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        p = out_dir / "grad_norm.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        made["grad_norm"] = p
    return made


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default="checkpoints/function_level/run/metrics.jsonl")
    ap.add_argument("--out", default="outputs/function_level")
    args = ap.parse_args()
    print(plot_training_curves(args.metrics, args.out))
