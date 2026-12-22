# DEVIATIONS.md — documented deviations from the SecureQwen paper

Everything below is a **conscious, logged deviation** required because (a) the
paper's official artifacts (PythonVulnDB, checkpoints) are not public, or
(b) the paper's reference stack is unavailable on this machine, or (c) the
paper itself is internally inconsistent. Nothing here was changed silently.

## 1. Data

| # | Paper | This repo | Reason |
|---|---|---|---|
| 1.1 | PythonVulnDB: 1.875M function-level snippets (Table 3/4), "data available on request" | **Mode B (reconstructed)**: same 3-source recipe (CodeParrot + GitHub scrape + synthetic). Outputs always labeled `reconstructed re-implementation`. | No public dataset; URLs for GitHub scraping keywords are unresolvable post-hoc. |
| 1.2 | Table 3: GitHub 43k / CodeParrot 1190k / synthetic 640k (printed total 1875k) | Same sources; synthetic via **Algorithm 1–2 templates (dry-run)** or a local open-weights model. | GPT-3.5/4o generation is a paid API (gated off; `SECUREQWEN_ALLOW_OPENAI=1` hook provided). CodeLlama-7b synthetic path supported via `--synthetic-mode local` with a different `--model-id`. |
| 1.3 | Table 4: five labelers — Bandit, Semgrep, SonarQube, CodeQL, PyLint | **Bandit (required) + PyLint (optional)** implemented. Semgrep implemented (pip install to enable). CodeQL hook present but disabled (DB-build per file is impractical at 1.9M scale). SonarQube unsupported (needs a server). | Missing tools are detected at runtime, logged (`analyzer availability: … missing (skipped): …`), and counted in `dataset_stats.json.tool_cwe_counts`. |
| 1.4 | Table 4 PyLint "Yes" for CWE-259 | PyLint maps only its exception-handling diagnostics → **CWE-703** (documented `src/data/tool_maps/pylint.yaml`). PyLint has no native security checks for CWE-259. | Tool capability reality; Table 4's "Yes" appears over-credited. |
| 1.5 | Table 4 counts (e.g. CWE-703 80k, SAFE 1580k) | Counts are whatever the reconstructed labeling yields; per-tool/per-CWE counts are saved. | Mode B is not the official dataset. |
| 1.6 | LLM-assisted labeling (GPT-4, CodeWhisperer, DeepSeek-Coder, CodeLlama) + 100-sample manual review | Not used (paid APIs). Static-analysis labels only. | No-budget constraint stated by the user; flagged here. |
| 1.7 | UNK = unparseable (332k in Table 4) | Same definition (`ast.parse` failure → `UNK`), excluded from train/test. | Faithful. |
| 1.8 | Paper does not describe deduplication | We deduplicate (exact hash; optional AST-canonical normalization) **before** splitting and assert zero cross-split leakage (test enforced). | Safety improvement over paper; leakage otherwise likely at 1.9M scale. |

## 2. Splits / balancing

| # | Paper | This repo | Reason |
|---|---|---|---|
| 2.1 | Function split 90/10 (Table 7) | 90/10, configurable. | Faithful. |
| 2.2 | **Source-code split: Table 7 says 80/20, but Tables 10+11 sum to 149,318/16,591 (165,909 total) = 90/10; Table 12 support 25,920.** | Default 90/10 (tables are ground truth); `data.test_size: 0.2` restores Table 7's literal value. | Paper-internal inconsistency. |
| 2.3 | Balancing: ≥1000/class floor; CWE cap 10,000; SAFE cap 30,000 (§5.1) | Same rules; floor/caps configurable; skipped classes logged, not fatal. | Faithful. |
| 2.4 | No validation split mentioned | Optional val slice carved from train (`val_size`), default 0. | Model selection support; paper-consistent when 0. |
| 2.5 | VUDENC: split/adaptation protocol omitted by paper | **70/15/15 per type** (matching Farasat & Posegga 2024), binary SAFE/VULNERABLE per type; logged. | Paper gap. |
| 2.6 | VUDENC F1 range 91.5–98.5%, acc 98.1–99.9% (Table 14) | Only reproducible with the model actually trained by the authors; our compare script reports deltas. | Mode B scope. |

## 3. Model / training

| # | Paper | This repo | Reason |
|---|---|---|---|
| 3.1 | CodeQwen1.5-7B, bfloat16, 16×A100-40GB (Table 7) | **tiny verification model** (random-init Qwen2 config) or LoRA/QLoRA on 7B for CUDA hosts. Transitions logged with a console banner + `train.log`. | GTX 1650 Ti 4GB, CPU-only torch build. |
| 3.2 | Table 7: per-device bs 4 × 16 GPUs but total train bs 32 (=4×16=64 ≠ 32) | Batch geometry resolved toward the **reported total (32)**: `accum = 32 / (per_device × world)`, logged at startup. | Paper-internal inconsistency. |
| 3.3 | Adam betas (0.9, 0.999) eps 1e-8 (Table 7) | `adamw_torch` (fused on CUDA). HF/PyTorch decoupled-weight-decay AdamW is the standard modern equivalent of TF Adam; plain PyTorch `Adam` has no epsilon-safety benefits here. | Optimizer-family naming drift; documented. |
| 3.4 | Hyperparameters **omitted by the paper**: lr_scheduler_type, warmup, weight_decay, max_grad_norm, class weighting, grad accumulation | Defaults set in `configs/base.yaml`: linear schedule, warmup 3%, wd 0.01, clip 1.0, no class weighting, accum per Table-32 geometry. | Informed defaults, flagged. |
| 3.5 | Transformers 4.41.1 / PyTorch 2.1.0 | transformers 5.27.1 / torch 2.8.0+cpu (pinned in `requirements.txt`). `warmup_ratio` (removed in transformers 5) converted to `warmup_steps`. | 2026 environment; API compat handled. |
| 3.6 | `max_position_embeddings` 65536 (64K context claim) | Backbone config kept as shipped, but **tokenization caps at `max_length: 2048`** (Tables 5/6/10/11 all show max 2048). | Paper's own data tables; 64K is the model ceiling, not the training length. |
| 3.7 | Padding behavior unspecified by paper | `pad_token_id` pinned (tokenizer's native `<fim_pad>` id 92298 ≠ EOS id 2), `padding_side: left`, EOS explicitly appended before padding; pooling index verified by unit test (`tests/test_model.py`). | Table 7 lists pad=bos=eos=2 for the paper's stack; the released tokenizer ships a distinct pad token — consistent pinning is what pooling correctness requires. |
| 3.8 | One epoch (Table 7) | Same for function/source tasks; VUDENC uses 4 epochs (small per-type data; paper regime unknown). | Logged. |

## 4. Evaluation

| # | Paper | This repo | Reason |
|---|---|---|---|
| 4.1 | Tables 8/12/14 metrics | Same metrics (per-class P/R/F1/support, acc, macro, weighted) via sklearn; confusion matrix PNG+CSV; token-length stats CSV. | Faithful. |
| 4.2 | Figures 5–8 | Equivalent artifacts (`confusion_matrix_*.png`, `training_loss.png`, `grad_norm.png`) from `metrics.jsonl` (per-step loss + grad_norm). | Faithful analogs. |
| 4.3 | Table 13 ablation (most_frequent / weighted / random) | All three strategies implemented and selectable (`--strategies a,b,c`); per-strategy labels stored per row. | Faithful. |
| 4.4 | "Side-by-side comparison" with 0.95 acc etc. | `src/compare_paper.py` emits `paper_comparison.json` with per-metric deltas; REPRO_REPORT template shows the table. Reproduced values depend on the trained model (not available locally). | Integrity: no fabricated numbers. |

## 5. Integrity notes

- No official artifacts exist; nothing here claims to be an exact replication.
- All smoke metrics are from a **random-init tiny model** and are explicitly
  labeled as not comparable to the paper (`outputs/*/smoke_summary.json`).
- No fabricated sample counts or plots: every number in `REPRO_REPORT.md`
  comes from a file on disk produced by a run in this repo, or is quoted from
  the paper and labeled as such.
