# REPRO_PLAN.md — SecureQwen re-implementation

Re-implementation of *"SecureQwen: Leveraging LLMs for vulnerability detection in Python codebases"*
(Mechri, Ferrag, Debbah — Computers & Security 148 (2025) 104151).

**Status:** reconstructed re-implementation. No official codebase, checkpoint, or PythonVulnDB dump is
public; "Data will be made available on request" (paper §Data availability). Everything here is rebuilt
from the paper's description and labeled **Mode B (reconstructed)** unless the user drops official
PythonVulnDB files into `data/raw/pythonvulndb/` (**Mode A**).

---

## 1. Environment audit (detected 2026-12-22)

| Item | Value | Consequence |
|---|---|---|
| OS | Windows 11 (10.0.26100), 12 logical cores | multiprocessing spawn; bandit/pylint run as subprocesses |
| RAM | 31.4 GB | OK for data prep of ≤ a few M snippets |
| GPU | NVIDIA GeForce GTX 1650 Ti, 4096 MiB, driver 621.47 | 4 GB VRAM — cannot fine-tune a 7B model locally |
| CUDA / torch | **torch 2.8.0+cpu (CUDA build absent, `torch.cuda.is_available() == False`)** | Local training runs CPU-only regardless of GPU |
| Python | 3.13.7 | bitsandbytes (QLoRA 4-bit) has no Windows/wheel support here; QLoRA reserved for Colab/Linux |
| Disk | 209 GB free on D: | Full CodeParrot sweep ≈ 290 GB shards streamed → only ~17 GB of filtered Python shards retained |
| Bandit | **not installed** → installed via pip in this setup | required labeler |
| Semgrep / CodeQL / SonarQube | not installed (SonarQube needs a server) | optional labelers, gracefully skipped, logged in DEVIATIONS.md |
| PyLint | 3.3.8 available | optional labeler |
| Reference stack (paper) | Transformers 4.41.1, PyTorch 2.1.0, 16×A100-40GB, bfloat16 | pinned modern versions instead (see requirements.txt); deviations recorded |

## 2. Data mode

- **Mode A** (official): loader accepts CSV / JSONL / Parquet under `data/raw/pythonvulndb/` with
  `code` + `label` columns (optional `split`). Activates automatically when files exist.
- **Mode B** (default, reconstructed): rebuilds a Python function-level corpus from
  1. CodeParrot `codeparrot/github-code-clean` (real code; filter `language == "python"` from the
    parquet `language` column; the repo has 880 parquet shards, ~339 MiB each, ~290 GB total — **never
    download all**; per-shard remote filtering or shard selection, `--max-shards` flag),
  2. optional GitHub scraping (off by default, needs `GITHUB_TOKEN`),
  3. optional synthetic generation via Algorithms 1–2 (off by default; **dry-run** mode uses local
    templates + `ast.parse` compilability check, no LLM calls; real generation needs a local
    open-weights LLM or an explicitly approved OpenAI hook — no paid API calls by default).
- Mode B outputs are always labeled `reconstructed re-implementation`, never "PythonVulnDB".

## 3. Training mode on this machine

Paper training = full fine-tune of CodeQwen1.5-7B, bfloat16, per-device bs 4 ×16 GPUs (Table 7).
This machine cannot run that (4 GB VRAM, CPU-only torch). Chosen local mode:

1. **`model_size: tiny`** — pipeline verification locally: same `Qwen2ForSequenceClassification`
   code path with a small random-init Qwen2Config (2 layers, hidden 128) + the *real* tokenizer.
   Proves tokenization, pooling, training loop, eval, and plots end-to-end in minutes.
2. **`model_size: full` + LoRA** — same 7B backbone with LoRA adapters (targets
   q/k/v/o/gate/up/down_proj, `modules_to_save=["score"]`), meant for a CUDA Colab/single-GPU host.
3. **`model_size: full` + full fine-tune** — reference config, for multi-GPU hosts (documented command
   in README; not runnable here).
Transitions between modes are **always logged prominently** (`train.log` + console banner).
QLoRA (4-bit NF4) is supported via config but requires bitsandbytes (Linux/Colab only).

## 4. Budgets

| Stage | Download | Compute (this machine) |
|---|---|---|
| Smoke (default) | 0 MB (offline fixtures + tiny model) | minutes on CPU |
| CodeParrot real smoke | 1 shard ≈ 339 MB | ~10 min CPU for extraction/labeling |
| CodeParrot full sweep | ~17 GB (Python-only shards) | needs user confirmation (>5 GB rule) |
| Synthetic (dry-run) | 0 | minutes |
| Synthetic (real, local LLM) | model download (user choice) | user-triggered |
| Full training | — | not on this machine; Colab T4/A100 or multi-GPU host |

## 5. Missing tools & fallbacks

| Tool | Status | Fallback |
|---|---|---|
| Bandit | installed (pip) | required labeler |
| Semgrep | absent | skipped; CWE coverage loss logged (esp. CWE-20/502 partial detections) |
| CodeQL | absent | skipped; logged |
| SonarQube | absent (needs server) | skipped; logged |
| PyLint | installed | optional labeler |
| LLM labeling (GPT-4 etc.) | not available, paid | not used; static-analyzer-only labeling (documented deviation) |

## 6. Pipeline (paper §4 → this repo)

```
collect (codeparrot/github scraping/synthetic) → extract functions (ast, 3–200 lines)
  → UNK tag on parse failures → static-analysis labeling (Bandit→CWE map, PyLint, …)
  → tie-break (most_frequent_cwe | weighted | random, seed 42) → dedup (hash, pre-split)
  → balance (≥1000/class keep, CWE cap 10k, SAFE cap 30k) → stratified split 90/10
  → tokenize (max_length 2048, dynamic padding) → train Qwen2ForSequenceClassification
  → evaluate (per-class P/R/F1, confusion matrix, curves) → compare vs paper tables
```

## 7. Confirmation gates

- [x] Environment audit done.
- [ ] **User confirmation required before:** any download >5 GB (full CodeParrot sweep), any paid API
      call, any multi-hour training job.
- [x] Smoke test runs without confirmation (offline or single-shard ≤ ~340 MB).
