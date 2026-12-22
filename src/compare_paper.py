"""Compare reproduction metrics against the paper's published tables.

Reference numbers hardcoded from the paper:
- Table 8 (function-level): support 15,731; acc 0.95; macro F1 0.95;
  weighted F1 0.95; per-class F1 0.84 (CWE-295) .. 0.99 (CWE-20/319).
- Table 12 (source-level): support 25,920; acc 0.92; macro F1 0.89;
  weighted F1 0.92; CWE-77 F1 0.45, CWE-78 F1 0.76.
- Table 14 (VUDENC): F1 91.5%..98.5%, accuracy 98.1%..99.9% per type.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .common import get_logger, read_json, write_json

logger = get_logger("compare_paper")

PAPER = {
    "function_level": {
        "support": 15731, "accuracy": 0.95, "macro_f1": 0.95, "weighted_f1": 0.95,
        "per_class_f1": {
            "CWE-20": 0.99, "CWE-22": 0.98, "CWE-259": 0.97, "CWE-295": 0.84,
            "CWE-319": 0.99, "CWE-327": 0.96, "CWE-330": 0.96, "CWE-377": 0.87,
            "CWE-400": 0.95, "CWE-502": 0.96, "CWE-605": 0.97, "CWE-703": 0.93,
            "CWE-78": 0.94, "CWE-89": 0.97, "SAFE": 0.94,
        },
    },
    "source_code_level": {
        "support": 25920, "accuracy": 0.92, "macro_f1": 0.89, "weighted_f1": 0.92,
        "per_class_f1": {
            "CWE-22": 0.93, "CWE-259": 0.97, "CWE-319": 0.85, "CWE-327": 0.91,
            "CWE-328": 0.94, "CWE-377": 0.92, "CWE-502": 0.98, "CWE-605": 0.86,
            "CWE-611": 0.99, "CWE-77": 0.45, "CWE-78": 0.76, "CWE-89": 0.98,
            "SAFE": 0.99,
        },
    },
    "vudenc": {
        # Table 14 SecureQwen columns
        "SQLInjection": {"precision": 0.979, "recall": 0.966, "f1": 0.966, "accuracy": 0.994},
        "XSS": {"precision": 0.949, "recall": 0.959, "f1": 0.959, "accuracy": 0.991},
        "CommandInjection": {"precision": 0.989, "recall": 0.982, "f1": 0.982, "accuracy": 0.997},
        "XSRF": {"precision": 0.969, "recall": 0.965, "f1": 0.965, "accuracy": 0.996},
        "RemoteCodeExecution": {"precision": 0.974, "recall": 0.974, "f1": 0.974, "accuracy": 0.997},
        "PathDisclosure": {"precision": 0.975, "recall": 0.975, "f1": 0.975, "accuracy": 0.994},
        "OpenRedirect": {"precision": 0.987, "recall": 0.985, "f1": 0.985, "accuracy": 0.994},
    },
}

TASK_TO_PAPER = {
    "function_level": "function_level",
    "source_code_level": "source_code_level",
    "vudenc": "vudenc",
}


def compare(task: str, outputs_dir: str = "outputs") -> dict:
    paper = PAPER[TASK_TO_PAPER[task]]
    out_dir = Path(outputs_dir) / task
    summary_path = out_dir / "eval_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(
            f"{summary_path} missing — run evaluate.py for {task} first")
    got = read_json(summary_path)
    rows = []
    if task == "vudenc":
        # got: {vtype: {accuracy, macro_f1, ...}} — per-type comparison
        for vtype, ref in paper.items():
            g = got.get(vtype, {})
            rows.append({
                "type": vtype,
                "paper_precision": ref["precision"], "ours_precision": g.get("precision"),
                "paper_recall": ref["recall"], "ours_recall": g.get("recall"),
                "paper_f1": ref["f1"], "ours_f1": g.get("macro_f1"),
                "paper_accuracy": ref["accuracy"], "ours_accuracy": g.get("accuracy"),
                "delta_f1": (g.get("macro_f1") - ref["f1"]) if g else None,
            })
    else:
        for key in ("support", "accuracy", "macro_f1", "weighted_f1"):
            rows.append({
                "metric": key, "paper": paper[key], "ours": got.get(key),
                "delta": (got.get(key) - paper[key])
                if isinstance(got.get(key), (int, float)) else None,
            })
        for cls, f1 in paper.get("per_class_f1", {}).items():
            ours = got.get("report", {}).get(cls, {}).get("f1-score")
            rows.append({
                "metric": f"f1[{cls}]", "paper": f1, "ours": ours,
                "delta": ours - f1 if isinstance(ours, (int, float)) else None,
            })
    result = {"task": task, "rows": rows}
    write_json(out_dir / "paper_comparison.json", result)
    logger.info("comparison written -> %s", out_dir / "paper_comparison.json")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare vs paper tables")
    ap.add_argument("--task", default="function_level",
                    choices=["function_level", "source_code_level", "vudenc"])
    args = ap.parse_args()
    compare(args.task)


if __name__ == "__main__":
    main()
