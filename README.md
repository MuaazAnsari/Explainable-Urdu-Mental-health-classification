# Urdu Mental Health Classification Pipeline

**Attention-fused dual-embedding hybrid DNN + soft-voting ML ensemble** for multi-class Urdu mental-health text classification (**anxiety / depression / normal**).

This repository is a modular, CLI-driven reimplementation of the experimental code used in our Q1 journal study. It supports two experimental arms that share the **same head architecture** and differ only in how the transformer backbone is used:

| Arm | Backbone | What is trained | Default use |
|-----|----------|-----------------|-------------|
| **Frozen** | 8 transformer backbones | Attention pool + DNN head only (embeddings precomputed once) | Full multi-backbone multi-seed ablation |
| **Fine-tuned** | Selected backbones (default: Multilingual MPNet + E5 Base) | Backbone + attention pool + DNN head end-to-end | Controlled comparison vs frozen |

Both arms then fit the same four classical classifiers (**LinearSVC**, **Logistic Regression**, **Random Forest**, **GBM/LightGBM**) on scaled penultimate DNN features and evaluate **all 15 non-empty subset combinations** via soft probability averaging.

> **No plotting and no statistical hypothesis tests.** Outputs are metric CSVs, NPZ prediction dumps, efficiency tables, and model checkpoints.

---

## Architecture

```
Raw Urdu tweet
    │
    ▼
Urdu-aware cleaning (NFKC, URLs, mentions, diacritics, emoji, …)
    │
    ├──────────────────────── Frozen arm ────────────────────────┐
    │  Frozen HF backbone (no grad)                              │
    │  → token embeddings + mean-pooled sentence embeddings      │
    │  (extracted ONCE per backbone, reused across seeds)        │
    │                                                            │
    └────────────────────── Fine-tuned arm ──────────────────────┤
       Trainable HF backbone (grad) on tokenized input_ids       │
                                                                 │
                    ┌────────────────────────────┐               │
                    │ MultiHeadAttentionPool     │               │
                    │ (TransformerEncoder × L    │               │
                    │  + learned attention score)│               │
                    └────────────┬───────────────┘               │
                                 │ attn_pooled                   │
                    sentence_emb │                               │
                                 ▼                               │
                    fuse = concat(attn_pooled, sentence_emb)     │
                                 │                               │
                    DNN: Linear → BN → ReLU → Dropout (× layers) │
                                 │ penultimate features          │
                    ┌────────────┴────────────┐                  │
                    │ Linear classifier head  │  (DNN-only preds)│
                    └─────────────────────────┘                  │
                                 │                               │
                    StandardScaler + 4 ML classifiers            │
                    soft-vote over 15 ablation combos            │
```


### Frozen-arm training defaults

| Parameter | Value |
|-----------|------:|
| DNN epochs (max) | 50 |
| Batch size | 64 |
| Learning rate | 1e-3 |
| Weight decay | 1e-2 |
| Early stop patience | 5 (monitor `val_loss`) |
| Train noise std | 0.01 |
| Embed batch size | 64 |
| Seeds | 42, 43, 44, 45, 46 |

### Fine-tuned-arm training defaults

| Parameter | Value |
|-----------|------:|
| Epochs (max) | 50 |
| Batch size | 32 |
| Backbone LR | 2e-5 |
| Head LR | 2e-4 |
| Weight decay | 0.01 |
| Early stop patience | 5 |
| AMP (CUDA) | enabled |
| Seeds | 42, 43, 44, 45, 46 |
| Default backbones | `mpnet_multilingual`, `multilingual_e5_base` |

---

## Candidate backbones

Defined in [`configs/backbones.yaml`](configs/backbones.yaml):

| Key | HuggingFace model | Dim |
|-----|-------------------|----:|
| `mpnet_multilingual` | `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` | 768 |
| `multilingual_e5_base` | `intfloat/multilingual-e5-base` | 768 |
| `bge_m3` | `BAAI/bge-m3` | 1024 |
| `labse` | `sentence-transformers/LaBSE` | 768 |
| `xlmr_base` | `xlm-roberta-base` | 768 |
| `mbert` | `bert-base-multilingual-cased` | 768 |
| `dunbaa_bert_32k` | `DunbaaBERT/DunbaaBERT_32k_base` | 768 |
| `roberta_urdu_small` | `urduhack/roberta-urdu-small` | 768 |

---

## Project structure

```
urdu-mental-health-classification/
├── configs/
│   ├── backbones.yaml           # HF backbone registry
│   ├── frozen_config.yaml       # Frozen-arm defaults
│   └── finetuned_config.yaml    # Fine-tuned-arm defaults
├── data/                        # Place your CSV here
├── outputs/                     # Metrics, CSVs, checkpoints
├── src/
│   ├── data/                    # Loading, cleaning, datasets
│   ├── embeddings/              # Backbone load + extract / tokenize
│   ├── models/                  # Attention pool, Hybrid DNN, FineTuned model, Focal loss
│   ├── training/                # Frozen & fine-tune trainers
│   ├── ensemble/                # 4 classifiers + 15-combo ablation
│   ├── evaluation/              # Classification metrics + multi-seed mean/std
│   ├── efficiency/              # Dummy-batch latency / throughput + train-time matrix
│   ├── pipeline/                # Frozen & fine-tuned experiment loops
│   └── utils/                   # Config, seed, device, wandb
├── main.py                      # CLI entry point
├── requirements.txt
├── setup.py
├── LICENSE
└── README.md
```

---

## Requirements

- **Python** 3.8+
- **GPU** recommended (CUDA). CPU works but is much slower, especially for fine-tuning.
- HuggingFace model downloads require internet on first run.

### Install

```bash
# Clone
git clone <your-repo-url>
cd urdu-mental-health-classification

# Virtual environment (recommended)
python -m venv .venv

# Windows
.venv\Scripts\activate
# Linux / macOS
# source .venv/bin/activate

pip install -r requirements.txt

# Optional editable install
pip install -e .
```

PyTorch CUDA builds: if the default `torch` wheel is CPU-only, install the matching CUDA build from [pytorch.org](https://pytorch.org/get-started/locally/) first, then re-run `pip install -r requirements.txt`.

---

## Data format

Place a CSV at e.g. `./data/mental_health.csv` with at least:

| Column | Description |
|--------|-------------|
| `urdu_tweet` (or set `--text_col`) | Raw Urdu (or mixed) text |
| `label` (or set `--label_col`) | Class label: anxiety / depression / normal (case-insensitive) |

Example:

```csv
urdu_tweet,label
مجھے بہت ڈر لگ رہا ہے,anxiety
آج موسم اچھا ہے,normal
...
```

---

## Quick start

### Frozen arm (all registered backbones × 5 seeds × 15 ensemble combos)

```bash
python main.py \
  --mode frozen \
  --data_path ./data/mental_health.csv \
  --output_dir ./outputs/frozen
```

### Fine-tuned arm (default MPNet + E5, 5 seeds)

```bash
python main.py \
  --mode finetuned \
  --data_path ./data/mental_health.csv \
  --output_dir ./outputs/finetuned
```

### Both arms

```bash
python main.py \
  --mode both \
  --data_path ./data/mental_health.csv \
  --output_dir ./outputs
```

### Smoke test (fast)

```bash
python main.py \
  --mode frozen \
  --data_path ./data/mental_health.csv \
  --backbones labse \
  --seeds 42 \
  --run_ensemble_ablation false \
  --epochs 3 \
  --profile_efficiency false \
  --output_dir ./outputs/smoke_frozen

python main.py \
  --mode finetuned \
  --data_path ./data/mental_health.csv \
  --finetune_backbones mpnet_multilingual \
  --finetune_seeds 42 \
  --finetune_epochs 2 \
  --profile_efficiency false \
  --output_dir ./outputs/smoke_finetuned
```

---

## Configuration

Defaults live in YAML. **CLI flags override YAML** for every supported key.

### YAML

- [`configs/frozen_config.yaml`](configs/frozen_config.yaml)
- [`configs/finetuned_config.yaml`](configs/finetuned_config.yaml)
- [`configs/backbones.yaml`](configs/backbones.yaml)

```bash
python main.py --mode frozen --config ./configs/frozen_config.yaml --data_path ./data/mental_health.csv
```

A fully resolved config is written to `<output_dir>/resolved_config.yaml` for reproducibility.

### CLI reference (common flags)

| Flag | Description |
|------|-------------|
| `--mode` | `frozen` \| `finetuned` \| `both` |
| `--config` | Path to YAML config |
| `--data_path` | CSV path (**required** unless set in YAML) |
| `--text_col` / `--label_col` | Column names |
| `--output_dir` | Results directory |
| `--device` | `auto` \| `cuda` \| `cpu` |
| `--backbones` | Frozen backbone keys, comma-separated |
| `--seeds` | Frozen seeds, e.g. `42,43,44` |
| `--epochs` / `--batch_size` / `--lr` | Frozen DNN training |
| `--attn_heads` / `--attn_layers` / `--dnn_hidden` | Architecture |
| `--dropout` / `--attn_dropout` / `--focal_gamma` | Regularization / loss |
| `--train_frac` / `--val_frac` / `--test_frac` | Split ratios |
| `--finetune_backbones` | Fine-tune backbone keys |
| `--finetune_seeds` | Fine-tune seeds |
| `--finetune_epochs` / `--finetune_batch_size` | Fine-tune schedule |
| `--finetune_lr_backbone` / `--finetune_lr_head` | Discriminative LRs |
| `--run_multiseed` | `true`/`false` (frozen) |
| `--run_ensemble_ablation` | `true`/`false` (15 combos vs full-only) |
| `--profile_efficiency` | Latency / train-time profiling |
| `--use_wandb` | Enable Weights & Biases logging |
| `--wandb_project` / `--wandb_run_name` / `--wandb_api_key` | W&B settings |

Full list: `python main.py --help`.

---


## Weights & Biases (optional)

```bash
export WANDB_API_KEY=your_key   # or pass --wandb_api_key

python main.py --mode frozen --data_path ./data/mental_health.csv --use_wandb true \
  --wandb_project urdu-mental-health --wandb_run_name frozen-full
```

If `use_wandb` is false or the package is missing, training proceeds without logging.

---

## Runtime notes

- **Frozen arm:** one full-corpus embedding pass per backbone, then cheap multi-seed DNN + ensemble. Most efficient for large ablation studies.  
- **Fine-tuned arm:** far more expensive (backbone forward/backward every step). Prefer fewer seeds / fewer backbones for pilots.  

The experiment also reports a controlled `linear_only` baseline for every
backbone: masked mean pooling followed by dropout and one linear classifier.
The 15 classifier-subset ensemble ablation is expanded only for `labse` and
`dunbaa_bert_32k` by default (`ensemble_ablation_backbones`); other backbones
run the fixed full ensemble. Both arms use the same masked mean pooling,
attention pool, 384→128 DNN, and five configured seeds.
- Peak GPU memory depends on backbone size (BGE-M3 / LaBSE are larger).  
- Set `CUDA_VISIBLE_DEVICES` to select a GPU.

---

## Citation

If you use this code, please cite the associated journal article (update with your final citation):

```bibtex
@article{your_citation_key,
  title   = {Frozen or Fine-Tuned? An Explainable Hybrid
  Transformer--Ensemble Architecture for Urdu Mental Health
  Classification},
  author  = {...},
  journal = {...},
  year    = {2026}
}
```

---

## License

MIT License — see [LICENSE](LICENSE).

---

## Acknowledgements

- HuggingFace Transformers & model authors (XLM-R, mBERT, LaBSE, BGE-M3, E5, MPNet, DunbaaBERT, UrduHack RoBERTa, …)  
- scikit-learn, PyTorch, LightGBM, Weights & Biases  
