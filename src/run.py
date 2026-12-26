"""End-to-end pipeline runner: data -> train -> evaluate -> compare.

Modes:
- smoke: offline fixtures + tiny model, few steps (default; no downloads).
- data:  run the data pipeline only.
- train: training only.  - eval: evaluation only.  - full: all stages.

Examples:
  python -m src.run --mode smoke                 # offline verification
  python -m src.run --mode full --config configs/function_level.yaml
  python -m src.run --mode data --codeparrot --codeparrot-max-shards 1
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import yaml

from .common import get_logger, load_config, set_seed, write_json

logger = get_logger("run")

FIXTURES = Path("tests/fixtures")


def stage_data(cfg_path: str, args) -> None:
    from .data.build_dataset import build_from_raw, mode_a_available
    import src.data.build_dataset as bd

    argv_backup = sys.argv
    sys.argv = [
        "build_dataset",
        "--config", cfg_path,
        "--mode", "B" if args.force_mode_b else "auto",
        "--label-set", load_config(cfg_path)["label_set"],
        "--codeparrot" if args.codeparrot else "--no-codeparrot",
        "--codeparrot-mode", args.codeparrot_mode,
        "--codeparrot-max-files", str(args.codeparrot_max_files),
        "--codeparrot-max-shards", str(args.codeparrot_max_shards),
        "--start-shard", str(args.start_shard),
        "--github" if args.github else "--no-github",
        "--synthetic" if args.synthetic else "--no-synthetic",
        "--synthetic-mode", args.synthetic_mode,
        "--synthetic-max-items", str(args.synthetic_max_items),
        "--strategies", args.strategies,
        "--tools", getattr(args, "tools", ""),
        "--seed", "42",
    ]
    try:
        if args.force_mode_b or not mode_a_available():
            build_from_raw(load_config(cfg_path), label_set=load_config(cfg_path)["label_set"]) \
                if False else None
        # delegate to the module CLI for exact behavior parity
        bd.main()
    finally:
        sys.argv = argv_backup


def _offline_fixture_dataset(label_set: str, n_total: int = 240,
                             out_dir: str | Path | None = None) -> str:
    """Build a deterministic offline dataset for pipeline verification.

    Generates compilable/vulnerable snippets with known labels, then runs the
    real extraction -> labeling -> split pipeline. Writes under an isolated
    `smoke_<label_set>` directory so real processed data is never overwritten.
    """
    import collections

    from .data.generate_synthetic import generate_safe_dryrun, generate_vulnerable_dryrun
    from .data.build_splits import build_splits
    from .data.label_static import label_snippets

    safe = generate_safe_dryrun(max_items=n_total // 2)
    vuln = generate_vulnerable_dryrun(max_items=n_total // 2)
    rows = [{**r, "code": r["code"]} for r in safe + vuln]
    # Only keep snippets inside function-level line bounds for extraction parity
    from .data.extract_functions import extract_or_unk

    snippets = []
    for r in rows:
        snippets.extend(s.to_row() for s in extract_or_unk(r["code"], source="fixture"))
    labeled = label_snippets(snippets, strategies=["most_frequent_cwe"],
                             tools=["bandit"], timeout=15.0)
    artifacts = build_splits(labeled, label_set=label_set, min_class_count=10,
                             cwe_cap=10000, safe_cap=10000, seed=42)
    out_dir = Path(out_dir) if out_dir else (
        Path("data/processed") / f"smoke_{label_set}")
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        if artifacts[split]:
            from .common import write_jsonl

            write_jsonl(out_dir / f"{split}.jsonl", artifacts[split])

    def _lc(split_rows):
        return dict(collections.Counter(str(r.get("label")) for r in split_rows))

    write_json(out_dir / "dataset_stats.json", {
        "mode": "B", "reconstructed": True, "fixture": True,
        "splits": {
            s: {"rows": len(artifacts[s]), "label_counts": _lc(artifacts[s])}
            for s in ("train", "val", "test")
        },
        "unk_count": artifacts["unk_count"],
    })
    logger.info("fixture dataset -> %s (train=%d test=%d)",
                out_dir, len(artifacts["train"]), len(artifacts["test"]))
    return str(out_dir)


def stage_train(cfg_path: str, max_steps: int | None, processed_dir: str | None) -> Path:
    from .train import train

    return train(cfg_path, max_steps=max_steps, processed_dir=processed_dir)


def stage_eval(cfg_path: str, checkpoint: str | None, processed_dir: str | None) -> dict:
    from .evaluate import evaluate_cli

    return evaluate_cli(cfg_path, checkpoint=checkpoint,
                        processed_dir=processed_dir)


def stage_compare(task: str) -> dict:
    from .compare_paper import compare

    return compare(task)


def run_smoke(cfg_path: str = "configs/function_level.yaml", max_steps: int = 3) -> dict:
    """Full offline verification: fixture data -> tiny train -> eval -> plots.

    Always forces the tiny verification model and isolated smoke paths, even
    when a full-Colab config is passed.
    """
    cfg = load_config(cfg_path)
    set_seed(cfg["seed"])
    task = cfg["task"]
    processed_dir = _offline_fixture_dataset(
        cfg["label_set"], out_dir=Path("data/processed") / f"smoke_{cfg['label_set']}")

    smoke_cfg = copy.deepcopy(cfg)
    smoke_cfg["model"]["size"] = "tiny"
    smoke_cfg["model"]["tuning"] = "full"
    smoke_cfg["paths"]["checkpoints"] = str(
        Path(cfg["paths"]["checkpoints"]) / "smoke")
    smoke_cfg["paths"]["outputs"] = str(Path(cfg["paths"]["outputs"]) / "smoke")
    smoke_cfg["paths"]["logs"] = str(Path(cfg["paths"]["logs"]) / "smoke")
    logs_dir = Path(smoke_cfg["paths"]["logs"])
    logs_dir.mkdir(parents=True, exist_ok=True)
    smoke_cfg_path = logs_dir / "smoke_config.yaml"
    smoke_cfg_path.write_text(yaml.safe_dump(smoke_cfg), encoding="utf-8")

    ckpt = stage_train(str(smoke_cfg_path), max_steps=max_steps,
                       processed_dir=processed_dir)
    result = stage_eval(str(smoke_cfg_path), checkpoint=str(ckpt),
                        processed_dir=processed_dir)
    out_dir = Path(cfg["paths"]["outputs"]) / task
    summary = {
        "mode": "smoke",
        "task": task,
        "checkpoint": str(ckpt),
        "test_rows": result["support"],
        "accuracy": result["accuracy"],
        "note": "verification run: tiny random-init model; metrics are NOT "
                "comparable to paper tables",
    }
    write_json(out_dir / "smoke_summary.json", summary)
    logger.info("SMOKE OK: %s", json.dumps(summary))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="SecureQwen pipeline runner")
    ap.add_argument("--mode", choices=["smoke", "data", "train", "eval",
                                       "full"], default="smoke")
    ap.add_argument("--config", default="configs/function_level.yaml")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--processed-dir", default=None)
    # data-stage passthroughs
    ap.add_argument("--codeparrot", action="store_true", default=False)
    ap.add_argument("--codeparrot-mode", default="shard")
    ap.add_argument("--codeparrot-max-files", type=int, default=2000)
    ap.add_argument("--codeparrot-max-shards", type=int, default=1)
    ap.add_argument("--start-shard", type=int, default=0)
    ap.add_argument("--github", action="store_true", default=False)
    ap.add_argument("--synthetic", action="store_true", default=False)
    ap.add_argument("--synthetic-mode", default="dry-run")
    ap.add_argument("--synthetic-max-items", type=int, default=600)
    ap.add_argument("--strategies", default="most_frequent_cwe")
    ap.add_argument("--tools", default="",
                    help="comma-separated labelers (default: all available)")
    ap.add_argument("--force-mode-b", action="store_true", default=False)
    args = ap.parse_args()

    if args.mode == "smoke":
        run_smoke(args.config, max_steps=args.max_steps or 3)
        return
    if args.mode == "data":
        stage_data(args.config, args)
    elif args.mode == "train":
        stage_train(args.config, args.max_steps, args.processed_dir)
    elif args.mode == "eval":
        stage_eval(args.config, args.checkpoint, args.processed_dir)
    elif args.mode == "full":
        stage_data(args.config, args)
        ckpt = stage_train(args.config, args.max_steps, None)
        stage_eval(args.config, str(ckpt), None)
        stage_compare(load_config(args.config)["task"])
        logger.info("full pipeline complete")


if __name__ == "__main__":
    main()
