# REPRO_REPORT.md — SecureQwen re-implementation run report

**Date:** 2026-12-22 · **Machine:** Windows 11, 12-core CPU, 31.4 GB RAM,
GTX 1650 Ti (4 GB, CUDA torch build absent — CPU-only torch 2.8.0) ·
**Data mode:** B (reconstructed) · **Training mode:** tiny verification model (CPU)

## 1. What was run (all verified on this machine)

### 1.1 Unit tests — `python -m pytest tests/ -q`

```
49 passed, 4 warnings in ~13s
```

Coverage: AST extraction (bounds 3–200, syntax→UNK), tie-breaking strategies
(most_frequent/weighted/random determinism), dedup + zero-leakage assertions,
tokenizer/EOS/padding + Qwen2ForSequenceClassification pooling-index tests
(batch>1, gradient reaches score head), config/Table-7 label sets, tool maps,
Mode-A loaders (CSV/JSONL/Parquet).

### 1.2 Offline smoke pipeline — `python -m src.run --mode smoke --max-steps 5`

Fixture data (offline, deterministic) → real tokenizer → tiny
Qwen2ForSequenceClassification → 5 training steps → evaluation → plots:

| Artifact | Path |
|---|---|
| Per-step metrics (loss, grad_norm) | `checkpoints/function_level/run/metrics.jsonl` |
| Loss curve (Fig. 6 analog) | `outputs/function_level/training_loss.png` |
| Grad-norm curve (Fig. 8 analog) | `outputs/function_level/grad_norm.png` |
| Confusion matrix (Fig. 5 analog) | `outputs/function_level/confusion_matrix_test.png` + `.csv` |
| Classification report (Table 8 analog) | `outputs/function_level/classification_report_test.csv/.json` |
| Token-length stats (Table 5 analog) | `outputs/function_level/token_stats_test.csv` |

Smoke metrics come from a **random-init tiny model** — explicitly not
comparable to the paper (`smoke_summary.json` carries that warning).

### 1.3 Real CodeParrot data path (1 shard, no confirmation gate)

- `collect_codeparrot.py --mode shard --max-shards 1` → 1 parquet shard
  (339 MB) cached in `data/raw/codeparrot/shards/`, **8,028 Python files**
  found in that shard, first 2,000 kept → `data/interim/codeparrot_files.jsonl`.
- Extraction: **13,754 snippets** from 2,000 files (10 s), 283 files UNK at
  file level (parse failures), 37 UNK snippets among first 1,500 labeled.
- Labeling (Bandit + PyLint, real runs, cached): 1,000 snippets in ~14 min
  (PyLint ~0.8 s/snippet dominates). Findings: 263 total —
  CWE-703: 246, CWE-78: 5, CWE-330: 5, CWE-259: 2, CWE-327/377/89/502: 1 each,
  CWE-427: 1 (bandit B607 partial-path, outside the paper's 15-class set —
  dropped by label filtering).
- Splits (real-labeled data, floor 10): train 862 / test 96
  (SAFE 745/83, CWE-703 117/13; classes below floor skipped and logged).
- Tiny-model training on this real split (5 steps) + evaluation:
  acc 0.8646 (majority-class baseline for that split; 5 steps of a tiny
  random model — verification only).
- Token stats on real snippets (Table 5 analog): SAFE mean 304.8,
  CWE-703 mean 492.0, truncation at 2048 present in the tail.

## 2. Side-by-side vs paper (placeholders where a real trained model is required)

| Reference | Paper value | This repo (Mode B, tiny-model smoke) | Status |
|---|---|---|---|
| Function-level support (Table 8) | 15,731 | 96 (real-labeled smoke split) | scaling run needed |
| Function-level accuracy | 0.95 | 0.86 (5-step tiny model, 2-class data) | not comparable |
| Function-level macro F1 | 0.95 | 0.06 (same) | not comparable |
| Source-level support (Table 12) | 25,920 | — | pipeline ready, run pending |
| Source-level accuracy / macro F1 | 0.92 / 0.89 | — | pipeline ready, run pending |
| VUDENC F1 range (Table 14) | 91.5–98.5% | — | requires VUDENC clone + training |
| Labeling ablation (Table 13) | mfc > weighted > random | all three strategies implemented; per-row labels stored | training comparison pending |

`src/compare_paper.py` fills the deltas automatically once a trained
checkpoint exists (`outputs/<task>/eval_summary.json`).

## 3. Budget consumed by the runs above

| Item | Amount |
|---|---|
| Downloads | 1 CodeParrot shard = 339 MB (+ ~50 MB tokenizer/configs) |
| Disk | ~0.5 GB total (shard, cache, checkpoints) |
| Paid API calls | **0** |
| Wall time | tests ~13 s; smoke ~27 s; shard collect ~35 s; labeling 1000 ~14 min (one-time, cached) |

## 4. Known limitations on this machine

1. **No CUDA torch build** → full/LoRA training must run elsewhere (commands below).
2. **4 GB VRAM** → even with CUDA, full 7B fine-tune impossible locally; LoRA
   (bf16 weights offloaded) still exceeds 4 GB → Colab T4/A100 recommended.
3. Semgrep/CodeQL/SonarQube absent → their Table-4 "Yes/Partial" coverage is
   partially unrepresented; per-tool counts show the actual labelers used.
4. PyLint labeling is slow (~0.8 s/file); use `--analyzer-timeout` and rely on
   the hash-keyed labeling cache (`data/interim/labeling_cache_*.jsonl`).
