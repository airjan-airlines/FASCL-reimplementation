A few directions:
Architecture
- Replace ViT with a Mamba-2 or xLSTM backbone — the patch-based ViT forces locality at patch boundaries, which is unnatural for financial data. State-space models handle variable-length contexts better.
- Cross-attention decoder instead of mean pooling: attend patches to a learned query token conditioned on sector/market-regime.
- Branching tower: one branch for short-horizon (1-5d) patterns, one for long-horizon (20-60d), fuse at embedding layer. FASCL's single embedding doing all horizons simultaneously is a tension.
Loss
- Current loss is essentially soft cross-entropy between two similarity matrices. The softmax temperature duel (τ_t=0.05 vs τ=0.01) is clever but fragile — the -1e9 diag hack is a smell. Replace with Sinkhorn-Knopp + optimal transport: enforce uniform allocation without ad-hoc masking.
- Add a temporal consistency term: same stock, adjacent days should have similar embeddings (a la BYOL's slow-moving average). FASCL has zero temporal regularization.
- Hierarchical contrast: cluster-level loss (sector) + instance-level loss. FASCL throws away sector info entirely.
Data
- Only 4,229 US equities is small for deep learning. Use global universe (10K+ stocks across 20+ markets) with market-ID embeddings.
- Add corporate actions / macro regimes as conditioning context, not just raw OHLCV. A 64-day window can't distinguish bull/bear/crisis regimes.
- Incorporate fundamentals (earnings, margins, debt ratios) as static tokens — stock returns are 80% cross-sectional (sector/quality/value) and only 20% time-series momentum. FASCL treats them as purely time-series.
Evaluation
- Portfolio simulation with transaction costs and capacity constraints is the only metric that matters. TC@K/FRC@K are proxies at best. The paper's Sharpe ratio table (Table 5) is thin — no turnover, no max drawdown, no benchmark relative to SPY.
- Out-of-time walk-forward test: train on 2010-2022, fine-tune only the last layer on 2023 monthly, then test on 2024 monthly. FASCL's single fixed split doesn't test adaptability.