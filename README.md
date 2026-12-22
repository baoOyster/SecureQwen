# SecureQwen — reconstructed re-implementation

Re-implementation of *"SecureQwen: Leveraging LLMs for vulnerability detection
in Python codebases"* (Mechri, Ferrag, Debbah, Computers & Security 148 (2025)
104151, doi:10.1016/j.cose.2024.104151).

No official codebase, checkpoint, or PythonVulnDB dump is public — everything
here is a **reconstructed re-implementation** (Mode B) unless you drop official
files into `data/raw/pythonvulndb/` (Mode A). See `REPRO_PLAN.md`,
`DEVIATIONS.md`, `REPRO_REPORT.md`.

## Layout

```
configs/            base.yaml + task configs (function_level, source_code_level, vudenc)
src/
  data/             collect_codeparrot, scrape_github, generate_synthetic,
                    extract_functions, label_static (+tool_maps/), build_splits,
                    load_official (Mode A), load_vudenc, build_dataset
  model/            modeling.py (Qwen2ForSequenceClassification, Table 7 verify),
                    tokenization.py (max_length 2048, EOS append, dynamic padding)
  train.py          HF Trainer, Table 7 geometry, resume, metrics.jsonl
  evaluate.py       classification report + confusion matrix + token stats
  compare_paper.py  deltas vs Tables 8/12/14
  plots.py          loss/grad-norm curves (Fig. 6/8 analogs)
  run.py            one-command pipeline (smoke/data/train/eval/full)
tests/              49 pytest cases (extraction, labeling, splits, pooling, configs)
```

## Quickstart (offline, no downloads)

```bash
pip install -r requirements.txt
python -m pytest tests/ -q                       # 49 tests
python -m src.run --mode smoke --max-steps 5     # end-to-end verification
python -m src.plots --metrics checkpoints/function_level/run/metrics.jsonl --out outputs/function_level
```

## Data pipeline (Mode B)

```bash
# 1 shard (~339 MB) real CodeParrot data — small, no confirmation needed
python -m src.data.collect_codeparrot --mode shard --max-shards 1 --max-files 2000

# optional: GitHub scraping (needs GITHUB_TOKEN; off by default)
python -m src.data.scrape_github --max-files-per-keyword 100

# optional: synthetic generation — dry-run templates (no LLM calls), Algorithms 1-2
python -m src.data.generate_synthetic --mode dry-run --max-items 600

# full build: extract -> label (Bandit+PyLint) -> dedup -> balance -> split
python -m src.run --mode data --config configs/function_level.yaml \
    --codeparrot --synthetic --strategies most_frequent_cwe
```

## Train / evaluate

```bash
# local verification (tiny model on CPU)
python -m src.train --config configs/function_level.yaml --max-steps 5
python -m src.evaluate --config configs/function_level.yaml
python -m src.compare_paper --task function_level
```

### Scaling commands (for CUDA hosts)

```bash
# Colab / single GPU (T4/A100), LoRA on CodeQwen1.5-7B:
python -m src.data.collect_codeparrot --mode stream --max-files 50000
python -m src.run --mode data --config configs/function_level.yaml --codeparrot --synthetic
# edit configs/base.yaml: model.size=full, model.tuning=lora, train.bf16=true
python -m src.train --config configs/function_level.yaml
python -m src.evaluate --config configs/function_level.yaml
python -m src.compare_paper --task function_level

# multi-GPU full fine-tune (paper Table 7 target; 16x A100-40GB):
torchrun --nproc_per_node=8 -m src.train --config configs/function_level.yaml
# (effective batch: per_device 4 x accum 1 x world 8 = 32; scale accum to keep 32)
```

QLoRA note: `model.tuning=qlora` requires bitsandbytes (Linux/Colab).

## Integrity

- `.gitignore` excludes `data/`, `checkpoints/`, `outputs/`, `logs/`, `.env`.
- Smoke metrics are labeled "not comparable" everywhere they are written.
- Every deviation is documented in `DEVIATIONS.md` — nothing silent.
