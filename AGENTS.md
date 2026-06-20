# FASCL Re-implementation Project

## Goal
Re-implement the FASCL paper (Future-Aligned Soft Contrastive Learning for cross-sectional asset retrieval) and replicate its results without data leakage.

## Environment
- **OS**: Windows, Python 3.14.6, pip 26.1.2, CUDA 12.6
- **GPU**: RTX 4080 SUPER (17.2 GB VRAM)
- **PyTorch**: 2.12.1+cu126 (installed with `--index-url https://download.pytorch.org/whl/cu126`)
- **Key constraint**: `torch.compile` requires triton, which is unavailable on Windows. Default to `--no-compile`.

## Architecture
- **Patch-based Transformer**: T=64, F=6, patch_size=4 → 16 patches, D=384, 8 blocks, 8 heads, FFN ratio=4
- **Parameters**: 14,185,728 (14.19M, matches paper exactly)
- **Input**: OHLCV + trading value (6 channels × 64 timesteps)
- **Output**: Embedding z ∈ ℝ³⁸⁴ (L2-normalized)
- **Loss**: Soft contrastive (cross-entropy between future-return correlation softmax and embedding cosine-similarity softmax)
  - Target temperature τ_t = 0.05, embedding temperature τ = 0.01
  - Diagonal masked with -1e9 (not -inf) to avoid 0×log(0/0) = NaN

## Training
- **Optimizer**: AdamW (β₁=0.9, β₂=0.999, wd=0.05, clip=1.0)
- **Scheduler**: Custom CosineWarmupLR with 5-epoch linear warmup, peak LR 1e-3, min LR 1e-6
- **Batch**: B=4096 (paper), 300 steps/epoch, 50 epochs
- **Mixed precision**: bf16 via AMP + GradScaler
- **Data**: 2010–2024 (train 2010–2022, val 2023, test 2024), ~4,229 US equities (NASDAQ + NYSE)

## Bugs Fixed
1. **NaN loss** (loss.py): Changed diagonal masking from `-inf` to `-1e9` to prevent 0 × log(0/0) in KL divergence.
2. **LR stuck at 0** (trainer.py): Added missing `self.scheduler.step()` after each optimizer step. The scheduler was never called, so LR stayed at 0 throughout training, preventing any learning.
3. **torch.compile crash on Windows** (trainer.py): Added triton availability check before calling `torch.compile`. Without triton, the first forward call triggers a `TritonMissing` exception at runtime (the `try/except` in `__init__` only catches compile-time errors, not deferred compilation).

## Package Structure
```
fascl/
  config.py       # FASCLConfig dataclass
  model.py        # FASCLEncoder (patch embed + Transformer)
  loss.py         # SoftContrastiveLoss (fixed)
  data.py         # FASCLDataset, create_dataloader, load_ticker_data
  trainer.py      # FASCLTrainer, CosineWarmupLR (fixed)
  evaluate.py     # Evaluator (TC@K, FRC@K, IC@K, SP@K), Retriever
  utils.py        # Synthetic data generators, seed helpers
scripts/
  run_fascl.py    # Entry point with --mode train/eval/full
data/             # Alpaca pull scripts (existing, from prior work)
checkpoints/      # Saved model states
```

## Next Steps
1. **Create data pipeline for 4,229 tickers** — download NASDAQ + NYSE stock data from Alpaca (SIP feed, requires paid plan) or free alternative (yfinance, polygon.io, etc.)
2. **Run full 50-epoch training** on real data with paper hyperparameters
3. **Validate** against paper's TC@K/FRC@K/IC@K/SP@K tables
4. **Reproduce paper figures** (t-SNE, retrieval heatmaps) in a notebook

## Known Issues
- `torch.compile` unavailable on Windows (no triton). Always pass `--no-compile` or set `compile_model=False`.
- Synthetic GBM data has no cross-sectional signal → model converges to uniform embeddings (loss = log(B)). Valid only for pipeline testing.
- Alpaca free tier (IEX feed) only covers S&P 500. Broad universe needs paid SIP subscription.
