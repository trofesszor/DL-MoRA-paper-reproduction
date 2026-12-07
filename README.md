# Reproduction Guide

## 1. Setup

```bash
git clone https://github.com/trofesszor/DL-MoRA-paper-reproduction.git
cd DL-MoRA-paper-reproduction

uv sync
```

## 2. Datasets

Download the datasets into the `datasets/` directory.

- **Hateful Memes:** `datasets/hateful_memes`
- **MM-IMDb:** `datasets/mmimdb`

The experiments use CLIP ViT-B/16 with MoRA and `missing.type=both`, `missing.ratio=0.7`.

## 3. Training configurations

### Hateful Memes

| Parameter | Value |
|---|---:|
| Epochs | 5 |
| Batch size | 16 |
| Learning rate | 0.01 |
| Weight decay | 0.1 |
| Optimizer | AdamW |
| Scheduler | Cosine |
| Seeds | 42, 43, 44 |
| Classes | 2 |
| Metric | AUROC |

### MM-IMDb

| Parameter | Value |
|---|---:|
| Epochs | 20 |
| Batch size | 16 |
| Gradient accumulation | 16 |
| Effective batch size | 256 |
| Learning rate | 0.01 |
| Weight decay | 0.02 |
| Optimizer | AdamW |
| Scheduler | Cosine |
| Warmup ratio | 0.1 |
| Seeds | 42, 43, 44 |
| Classes | 23 |
| Metric | Macro F1 |

### MoRA configuration

| Parameter | Value |
|---|---:|
| Backbone | CLIP ViT-B/16 |
| Start layer | 10 |
| Rank | 4 |
| Alpha | 0.001 |
| Dropout | 0.1 |
| Mixed precision | Enabled |

## 4. Run experiments

Run the experiments on the GPU cluster, from the project directory, with the appropriate configuration.

```bash
python -m src.main dataset=hatememes training.epochs=5 training.seed=42
python -m src.main dataset=hatememes training.epochs=5 training.seed=43
python -m src.main dataset=hatememes training.epochs=5 training.seed=44

python -m src.main dataset=mmimdb training.epochs=20 training.seed=42
python -m src.main dataset=mmimdb training.epochs=20 training.seed=43
python -m src.main dataset=mmimdb training.epochs=20 training.seed=44
```

The cluster runs used Slurm with one RTX 3060 GPU, 4 CPU cores, 8 GB RAM and a 4.5-hour time limit.

## 5. Results

| Dataset | Paper | Reproduced |
|---|---:|---:|
| Hateful Memes (AUROC) | 70.15 | 70.45 ± 0.70 |
| MM-IMDb (Macro F1) | 52.97 | 52.01 ± 1.11 |

Values are percentages; reported deviations are sample standard deviations across three seeds.

## 6. Limitations

- Food-101 was not evaluated.
- No separate CLIP-only baseline was evaluated.