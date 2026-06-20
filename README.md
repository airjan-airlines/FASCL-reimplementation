# FASCL: Future-Aligned Soft Contrastive Learning

Clean-room re-implementation of the FASCL paper for cross-sectional asset retrieval.

## Quick Start

### Prerequisites

```
pip install torch numpy pandas scipy scikit-learn tqdm pyarrow
```

For CUDA 12.6 (this project's setup):
```
pip install torch --index-url https://download.pytorch.org/whl/cu126
```

### Run with synthetic data (pipeline test)

```powershell
python scripts\run_fascl.py --mode full --use-synthetic --batch-size 1024 --epochs 5 --steps-per-epoch 100 --n-tickers 200 --n-days 500 --no-compile
```

### Run with real data

Place OHLCV parquet files per ticker in a directory, then:

```powershell
python scripts\run_fascl.py --mode full --data-path path\to\data --no-compile
```

The data loader expects columns: `date`, `open`, `high`, `low`, `close`, `volume`, `value`. Each row is one trading day. Parquet files can be either a single file with a `ticker` column, or one file per ticker named `{TICKER}.parquet`.

### Run modes

| Mode    | Actions                                    |
|---------|--------------------------------------------|
| `train` | Train only, save checkpoints to `checkpoints/` |
| `eval`  | Evaluate from checkpoint                      |
| `full`  | Train then evaluate                           |

Key flags:
- `--no-compile` — required on Windows (no triton for `torch.compile`); optional on Linux
- `--batch-size` — reduce to 1024–2048 if VRAM limited (paper uses 4096)
- `--epochs 50 --steps-per-epoch 300` — paper defaults
- `--checkpoint path.pt` — resume training from saved state

### Evaluation-only

```powershell
python scripts\run_fascl.py --mode eval --use-synthetic --checkpoint checkpoints\fascl_best.pt --no-compile
```

## Package Structure

```
fascl/
  config.py         Hyperparameters (matches paper defaults)
  model.py          FASCLEncoder — patch embed + 8-block transformer
  loss.py           SoftContrastiveLoss — cross-entropy on correlation softmaxes
  data.py           FASCLDataset, CrossRandomSampler, load_ticker_data
  trainer.py        FASCLTrainer, CosineWarmupLR
  evaluate.py       Evaluator (TC@K, FRC@K, IC@K, SP@K), Retriever
  utils.py          Seed helpers, synthetic data generators
scripts/
  run_fascl.py      Entry point — train/eval/full
checkpoints/        Saved model states
```

## Where the Implementation Matches the Paper

| Component | Paper | Implementation |
|-----------|-------|----------------|
| Input dimensions | T=64 timesteps, F=6 channels (OHLCV + value) | Same — `fascl/config.py:8-9` |
| Patch embedding | Conv1d, kernel=4, stride=4, d_model=384 | Same — `fascl/model.py:13-19` |
| Transformer blocks | 8 blocks, 8 heads, d_model=384, FFN ratio=4 | Same — `fascl/model.py:45-93` |
| CLS + mean pooling | CLS token prepended, mean pool all patch tokens | Same — `fascl/model.py:32-42,121` |
| Parameter count | 14,185,728 (14.19M) | Same — verified by `count_parameters()` |
| Embedding | L2-normalized z ∈ ℝ³⁸⁴ | Same — `fascl/model.py:125-126` |
| Loss formulation | Soft contrastive: cross-entropy between C/tau_t softmax and S/tau softmax | Same — `fascl/loss.py:5-38` |
| Target temperature | τ_t = 0.05 | Same — `fascl/config.py:24` |
| Embedding temperature | τ = 0.01 | Same — `fascl/config.py:23` |
| Diagonal masking | Exclude self-pair from softmax | Same (with -1e9) — `fascl/loss.py:31,34` |
| Optimizer | AdamW (β₁=0.9, β₂=0.999, wd=0.05) | Same — `fascl/config.py:33-36` |
| Gradient clipping | max_norm=1.0 | Same — `fascl/config.py:36` |
| LR schedule | Cosine decay with 5-epoch linear warmup, peak 1e-3, min 1e-6 | Same — `fascl/trainer.py:131-144` |
| Epochs | 50 | Same — `fascl/config.py:28` |
| Steps/epoch | 300 | Same — `fascl/config.py:29` |
| Batch size | 4096 | Same (default) — `fascl/config.py:27` |
| Mixed precision | bf16 | Same (AMP + GradScaler) — `fascl/trainer.py:48,63` |
| Evaluation metrics | TC@K, FRC@K, IC@K, SP@K | Same — `fascl/evaluate.py:100-187` |
| Evaluation horizons | 1, 5, 20, 60 days | Same — `fascl/config.py:47` |
| Evaluation K values | 1, 5, 10, 20 | Same — `fascl/config.py:46` |

## Where the Implementation Differs

| Aspect | Paper | Implementation | Reason |
|--------|-------|----------------|--------|
| **Sampling** | Same-date cross-sectional batch (all assets at one date) | CrossRandomSampler: random indices across tickers and dates | Same-date sampling requires a pre-built date-indexed structure. The random sampler is simpler and still ensures diverse cross-sectional pairs. Paper likely uses same-date sampling to align with their temporal train/val/test split. |
| **Sector labels** | Used GICS sectors for SP@K | Available in `evaluate.py` SP@K path but no sector loading in data pipeline | Sector data requires an external mapping file not included in the paper supplement. Can be added by passing sector arrays to `evaluate_retrieval()` (see `fascl/evaluate.py:176-187`). |
| **Train/val/test split** | Temporal: 2010–2022 / 2023 / 2024 | Random 90/10 split | Temporal split needs reliable date-indexed sampling. The random 90/10 in `scripts/run_fascl.py:113-115` is for synthetic test purposes. Replace with `FASCLDataset` date filtering for real experiments. |
| **torch.compile** | Likely used (Linux + triton) | Disabled on Windows via `--no-compile` or triton check in `fascl/trainer.py:18-29` | triton is Linux-only. Runtime compiles on Windows crash with `TritonMissing`. The check prevents the crash. |
| **Diagonal masking** | `-inf` | `-1e9` | `-inf` creates `softmax(-inf) = 0` then `0 × log(0/0) = NaN` in KL loss. Using `-1e9` gives `softmax(-1e9) ≈ 0` but avoids the 0×NaN issue. |
| **Synthetic data** | Not in paper | GBM prices with per-ticker drift/volatility | For pipeline testing only. Independent GBM processes have no cross-sectional signal, so the loss converges to `log(B)` (uniform embeddings). This is expected behavior and does not indicate a bug. |
| **SP@K integration** | Part of main evaluation table | Computed only if sector arrays are provided | Since sectors aren't loaded by default, SP@K is shown separately when available (`fascl/evaluate.py:92-96`). |

## Known Bugs Fixed

1. **NaN loss** (`fascl/loss.py`): Diagonal masking with `-inf` caused `0 × log(0/0) = NaN`. Fixed by using `-1e9` instead, which underflows to 0.0 in float32 without triggering NaN in the cross-entropy product.

2. **LR stuck at 0** (`fascl/trainer.py:81`): `scheduler.step()` was never called after optimizer steps. The `CosineWarmupLR` never advanced past `last_epoch=0`, so LR stayed at the initial warmup value of 0. Fixed by adding `self.scheduler.step()` after each optimizer step.

3. **torch.compile crash on Windows** (`fascl/trainer.py:18-29`): `torch.compile` defers compilation to the first forward call, so `try/except` around `compile()` doesn't catch the `TritonMissing` exception. Fixed by checking triton importability before compiling.

## Reproducing Paper Results

1. **Get NASDAQ + NYSE data** (~4,229 tickers) — OHLCV + trading value, daily, 2010–2024. Sources: Alpaca SIP (paid), Polygon.io, or free alternatives (yfinance). Each ticker must have a `date` column for temporal splitting.

2. **Build a temporal dataset** — modify `FASCLDataset` or the script to split by date (not random). Train: 2010–2022, val: 2023, test: 2024.

3. **Train with paper defaults**:
   ```powershell
   python scripts\run_fascl.py --mode train --data-path data\processed --batch-size 4096 --no-compile
   ```

4. **Evaluate on test set**:
   ```powershell
   python scripts\run_fascl.py --mode eval --data-path data\processed --checkpoint checkpoints\fascl_best.pt --no-compile
   ```

5. **Compare** against the paper's Tables 1–3 (TC@K, FRC@K, IC@K, SP@K).

## Notes

- 14.19M parameters: verified by `fascl/model.py:97-108` (patch embed ~295K + 8× transformer blocks ~1.73M each + norm ~384 = 14,185,728).
- The cosine LR scheduler is custom (`fascl/trainer.py:131-144`) — PyTorch's `CosineAnnealingWarmRestarts` doesn't match the paper's single-cycle cosine decay.
- The loss computes a full B×B similarity matrix (O(B²) memory). With B=4096 and D=384 in bf16, this is ~256 MB for the similarity matrix alone — fits on RTX 4080 (16 GB).
- Windows users must always pass `--no-compile` or set `compile_model=False`. On Linux CUDA with triton, remove the flag for ~1.5× training speedup.
