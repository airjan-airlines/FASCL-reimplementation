from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader


class FASCLDataset(Dataset):
    def __init__(
        self,
        ticker_data: dict[str, pd.DataFrame],
        T: int = 64,
        H: int = 64,
        feature_cols: Optional[list[str]] = None,
    ):
        self.T = T
        self.H = H
        self.feature_cols = feature_cols or ["open", "high", "low", "close", "volume", "value"]

        self.samples: list[dict] = []
        self._date_to_indices: dict[str, list[int]] = {}

        for ticker, df in ticker_data.items():
            df = df.sort_values("date").reset_index(drop=True)
            dates = pd.to_datetime(df["date"]).values
            prices = df["close"].values.astype(np.float64)
            features = df[self.feature_cols].values.astype(np.float32)
            total_len = len(df)
            max_start = total_len - T - H
            if max_start <= 0:
                continue
            for start_idx in range(max_start + 1):
                x = features[start_idx: start_idx + T].copy()
                x = (x - x.mean(axis=0, keepdims=True)) / x.std(axis=0, keepdims=True).clip(min=1e-8)
                end_idx = start_idx + T
                future_prices = prices[end_idx: end_idx + H]
                last_close = prices[end_idx - 1]
                future_returns = (future_prices - last_close) / (last_close + 1e-8)
                future_returns = future_returns.astype(np.float32)
                if len(future_returns) < self.H:
                    future_returns = np.pad(future_returns, (0, self.H - len(future_returns)), constant_values=0.0)
                anchor_date = str(dates[end_idx - 1])[:10]
                idx = len(self.samples)
                self.samples.append({
                    "x": x.astype(np.float32),
                    "future_returns": future_returns,
                    "ticker": ticker,
                    "date": anchor_date,
                })
                self._date_to_indices.setdefault(anchor_date, []).append(idx)

        self._dates = sorted(self._date_to_indices.keys())

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        return s


def create_dataloader(
    dataset: Dataset,
    batch_size: int,
    steps_per_epoch: int,
    num_workers: int = 0,
    prefetch_factor: Optional[int] = 2,
    subset_indices: Optional[list[int]] = None,
) -> DataLoader:
    from torch.utils.data import Sampler

    class CrossDateSampler(Sampler):
        def __init__(self, ds: FASCLDataset, batch_size: int, steps: int, indices: Optional[list[int]]):
            self.batch_size = batch_size
            self.steps = steps
            self.rng = np.random.default_rng()
            if indices is not None:
                idx_set = set(indices)
                self._date_to_indices = {}
                for i in indices:
                    d = ds.samples[i]["date"]
                    self._date_to_indices.setdefault(d, []).append(i)
                self._dates = sorted(self._date_to_indices.keys())
            else:
                self._date_to_indices = ds._date_to_indices
                self._dates = ds._dates

        def __iter__(self):
            for _ in range(self.steps):
                date = self.rng.choice(self._dates)
                pool = self._date_to_indices[date]
                if len(pool) >= self.batch_size:
                    idx = self.rng.choice(pool, size=self.batch_size, replace=False).tolist()
                else:
                    idx = self.rng.choice(pool, size=self.batch_size, replace=True).tolist()
                yield idx

        def __len__(self):
            return self.steps

    sampler = CrossDateSampler(dataset, batch_size, steps_per_epoch, subset_indices)
    return DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
        pin_memory=True,
    )


def load_ticker_data(data_path: str) -> dict[str, pd.DataFrame]:
    data_path = Path(data_path)
    ticker_data: dict[str, pd.DataFrame] = {}
    if data_path.is_file() and data_path.suffix == ".parquet":
        df = pd.read_parquet(data_path)
        for ticker, group in df.groupby("ticker"):
            ticker_data[ticker] = group.reset_index(drop=True)
    elif data_path.is_dir():
        for f in sorted(data_path.glob("*.parquet")):
            df = pd.read_parquet(f)
            ticker_data[f.stem] = df
    else:
        raise ValueError(f"data_path must be a parquet file or directory: {data_path}")
    return ticker_data
