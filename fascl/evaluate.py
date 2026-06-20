from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from fascl.config import FASCLConfig
from fascl.model import FASCLEncoder


class Retriever:
    def __init__(self, model: FASCLEncoder, cfg: FASCLConfig, device: torch.device):
        self.model = model.eval().to(device)
        self.cfg = cfg
        self.device = device

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device, non_blocking=True)
        return self.model.encode_batch(x)

    def retrieve(
        self,
        query_embeddings: torch.Tensor,
        corpus_embeddings: torch.Tensor,
        top_k: int = 20,
        exclude_self: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sim = F.normalize(query_embeddings, dim=1) @ F.normalize(corpus_embeddings, dim=1).T

        if exclude_self and sim.shape[0] == sim.shape[1]:
            eye = torch.eye(sim.shape[0], device=sim.device, dtype=torch.bool)
            sim[eye] = -float("inf")

        topk_scores, topk_indices = sim.topk(top_k, dim=1)
        return topk_indices, topk_scores


class Evaluator:
    def __init__(self, cfg: FASCLConfig, device: torch.device):
        self.cfg = cfg
        self.device = device

    @torch.no_grad()
    def compute_embeddings(
        self,
        model: FASCLEncoder,
        x_tensor: torch.Tensor,
    ) -> torch.Tensor:
        model.eval()
        x = x_tensor.to(self.device, non_blocking=True)
        z = model.encode_batch(x)
        return z.cpu()

    def evaluate_retrieval(
        self,
        query_embeddings: torch.Tensor,
        corpus_embeddings: torch.Tensor,
        query_future_returns: torch.Tensor,
        corpus_future_returns: torch.Tensor,
        query_sectors: Optional[np.ndarray] = None,
        corpus_sectors: Optional[np.ndarray] = None,
        top_ks: tuple = (1, 5, 10, 20),
        horizons: tuple = (1, 5, 20, 60),
    ) -> dict:
        sim = F.normalize(query_embeddings, dim=1) @ F.normalize(corpus_embeddings, dim=1).T

        results = {}

        for k in top_ks:
            topk_scores, topk_indices = sim.topk(k, dim=1)
            topk_indices_np = topk_indices.cpu().numpy()

            for h in horizons:
                if h > 0:
                    tc = self._trend_consistency(
                        query_future_returns, corpus_future_returns, topk_indices_np, k, h
                    )
                    results[f"TC@{k}_{h}d"] = tc

                    frc = self._future_return_correlation(
                        query_future_returns, corpus_future_returns, topk_indices_np, k, h
                    )
                    results[f"FRC@{k}_{h}d"] = frc

                    ic = self._information_coefficient(
                        query_future_returns, corpus_future_returns, topk_indices_np, k, h
                    )
                    results[f"IC@{k}_{h}d"] = ic

            if query_sectors is not None and corpus_sectors is not None:
                sp = self._sector_precision(
                    query_sectors, corpus_sectors, topk_indices_np, k
                )
                results[f"SP@{k}"] = sp

        return results

    def _trend_consistency(
        self,
        query_returns: torch.Tensor,
        corpus_returns: torch.Tensor,
        topk_indices: np.ndarray,
        k: int,
        horizon: int,
    ) -> float:
        Q = query_returns.shape[0]
        h = min(horizon, query_returns.shape[1], corpus_returns.shape[1])
        q_cum = query_returns[:, :h].sum(dim=1)

        total = 0.0
        count = 0
        for i in range(Q):
            peers = topk_indices[i]
            peer_cum = corpus_returns[peers][:, :h].sum(dim=1)
            q_sign = q_cum[i].sign().item()
            if q_sign == 0:
                continue
            total += (peer_cum.sign() == q_sign).float().sum().item()
            count += k

        return (total / count * 100) if count > 0 else 0.0

    def _future_return_correlation(
        self,
        query_returns: torch.Tensor,
        corpus_returns: torch.Tensor,
        topk_indices: np.ndarray,
        k: int,
        horizon: int,
    ) -> float:
        Q = query_returns.shape[0]
        h = min(horizon, query_returns.shape[1], corpus_returns.shape[1])
        q_sub = query_returns[:, :h]
        q_centered = q_sub - q_sub.mean(dim=1, keepdim=True)
        q_norm = q_centered.norm(p=2, dim=1, keepdim=True).clamp(min=1e-8)
        q_unit = q_centered / q_norm

        total = 0.0
        for i in range(Q):
            peers = topk_indices[i]
            p_sub = corpus_returns[peers][:, :h]
            p_centered = p_sub - p_sub.mean(dim=1, keepdim=True)
            p_norm = p_centered.norm(p=2, dim=1, keepdim=True).clamp(min=1e-8)
            p_unit = p_centered / p_norm
            corrs = (q_unit[i:i+1] @ p_unit.T).squeeze(0)
            total += corrs.sum().item()

        return total / (Q * k)

    def _information_coefficient(
        self,
        query_returns: torch.Tensor,
        corpus_returns: torch.Tensor,
        topk_indices: np.ndarray,
        k: int,
        horizon: int,
    ) -> float:
        Q = query_returns.shape[0]
        h = min(horizon, query_returns.shape[1], corpus_returns.shape[1])
        q_cum = query_returns[:, :h].sum(dim=1).numpy()

        consensus = np.zeros(Q)
        for i in range(Q):
            peers = topk_indices[i]
            consensus[i] = corpus_returns[peers][:, :h].sum(dim=1).mean().item()

        mask = ~(np.isnan(q_cum) | np.isnan(consensus))
        if mask.sum() < 3:
            return 0.0
        rho, _ = spearmanr(q_cum[mask], consensus[mask])
        return float(rho) if not np.isnan(rho) else 0.0

    def _sector_precision(
        self,
        query_sectors: np.ndarray,
        corpus_sectors: np.ndarray,
        topk_indices: np.ndarray,
        k: int,
    ) -> float:
        Q = len(query_sectors)
        total = 0.0
        for i in range(Q):
            peers = topk_indices[i]
            total += (corpus_sectors[peers] == query_sectors[i]).sum()
        return total / (Q * k) * 100


def run_evaluation(
    model: FASCLEncoder,
    cfg: FASCLConfig,
    query_data: list[dict],
    corpus_data: list[dict],
    device: torch.device,
) -> dict:
    evaluator = Evaluator(cfg, device)

    q_x = torch.stack([torch.from_numpy(d["x"]) for d in query_data]).float()
    q_x = q_x.transpose(1, 2)
    q_future = torch.stack([torch.from_numpy(d["future_returns"]) for d in query_data]).float()

    c_x = torch.stack([torch.from_numpy(d["x"]) for d in corpus_data]).float()
    c_x = c_x.transpose(1, 2)
    c_future = torch.stack([torch.from_numpy(d["future_returns"]) for d in corpus_data]).float()

    q_z = evaluator.compute_embeddings(model, q_x)
    c_z = evaluator.compute_embeddings(model, c_x)

    q_sectors = np.array([d.get("sector", "") for d in query_data], dtype=object)
    c_sectors = np.array([d.get("sector", "") for d in corpus_data], dtype=object)

    results = evaluator.evaluate_retrieval(
        q_z, c_z, q_future, c_future, q_sectors, c_sectors,
        top_ks=cfg.eval_top_ks,
        horizons=cfg.eval_horizons,
    )

    return results
