import math
import random
from typing import Optional

import numpy as np
import torch


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def count_parameters(model: torch.nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


def zscore_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    mean = x.mean(axis=0, keepdims=True)
    std = x.std(axis=0, keepdims=True).clip(min=eps)
    return (x - mean) / std


def generate_synthetic_ticker_data(
    n_tickers: int = 500,
    n_days: int = 2000,
    T: int = 64,
    H: int = 64,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    ticker_data = {}

    for i in range(n_tickers):
        mu = rng.uniform(-0.0005, 0.0005)
        sigma = rng.uniform(0.005, 0.03)
        log_returns = rng.normal(mu, sigma, size=n_days + H)
        price = 100.0 * np.exp(np.cumsum(log_returns))

        spread = sigma * price * rng.uniform(0.001, 0.005, size=n_days + H)
        volume = np.abs(rng.lognormal(15, 1, size=n_days + H))

        data = np.zeros((n_days + H, 6), dtype=np.float32)
        data[:, 3] = price
        data[:, 0] = price - spread
        data[:, 1] = price + spread
        data[:, 2] = price - spread * rng.uniform(0.5, 1.0, size=n_days + H)
        data[:, 4] = volume
        data[:, 5] = price * volume

        ticker_data[f"TICKER_{i:04d}"] = data

    return ticker_data


def prepare_samples_from_synthetic(
    ticker_data: dict[str, np.ndarray],
    T: int = 64,
    H: int = 64,
    max_samples: Optional[int] = None,
) -> list[dict]:
    samples = []
    for ticker, data in ticker_data.items():
        prices = data[:, 3]
        n = len(data)
        max_start = n - T - H
        for s in range(max_start + 1):
            x = data[s:s + T].copy()
            x = (x - x.mean(axis=0, keepdims=True)) / x.std(axis=0, keepdims=True).clip(min=1e-8)

            future_prices = prices[s + T:s + T + H]
            last_close = prices[s + T - 1]
            rets = np.diff(np.concatenate([[last_close], future_prices])) / last_close

            samples.append({
                "x": x.astype(np.float32),
                "future_returns": rets.astype(np.float32),
                "ticker": ticker,
            })
            if max_samples and len(samples) >= max_samples:
                break
        if max_samples and len(samples) >= max_samples:
            break
    return samples
