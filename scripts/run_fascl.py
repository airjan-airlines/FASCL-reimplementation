import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fascl.config import FASCLConfig
from fascl.trainer import FASCLTrainer
from fascl.evaluate import Evaluator
from fascl.utils import set_seed
from fascl.data import FASCLDataset, create_dataloader


def make_synthetic_ticker_data(
    n_tickers: int = 500,
    n_days: int = 2000,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    data = {}
    for i in range(n_tickers):
        mu = rng.uniform(-0.0005, 0.0005)
        sigma = rng.uniform(0.008, 0.035)
        log_ret = rng.normal(mu, sigma, size=n_days + 128)
        price = 100.0 * np.exp(np.cumsum(log_ret))
        spread = sigma * price * np.abs(rng.normal(0.003, 0.002, size=n_days + 128))
        volume = np.abs(rng.lognormal(15, 1, size=n_days + 128))

        dates = pd.bdate_range("2010-01-01", periods=n_days + 128)
        dates = dates[:len(price)]

        df = pd.DataFrame({
            "date": dates,
            "open": price - spread,
            "high": price + np.abs(spread) * (1.0 + np.abs(rng.normal(0, 0.3, size=n_days + 128))),
            "low": price - np.abs(spread) * (1.0 + np.abs(rng.normal(0, 0.3, size=n_days + 128))),
            "close": price,
            "volume": volume,
            "value": price * volume,
        })
        data[f"TICK_{i:04d}"] = df
    return data


def main():
    parser = argparse.ArgumentParser(description="FASCL: Future-Aligned Soft Contrastive Learning")
    parser.add_argument("--mode", type=str, default="full", choices=["train", "eval", "full"])
    parser.add_argument("--data-path", type=str, default="")
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--steps-per-epoch", type=int, default=300)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--use-synthetic", action="store_true")
    parser.add_argument("--n-tickers", type=int, default=500)
    parser.add_argument("--n-days", type=int, default=2000)
    parser.add_argument("--no-compile", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {p.total_memory / 1e9:.1f} GB")

    cfg = FASCLConfig(
        batch_size=args.batch_size,
        epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
        lr=args.lr,
        seed=args.seed,
        compile_model=(not args.no_compile and device.type == "cuda"),
    )

    print(f"\n{'='*60}")
    print("FASCL Configuration")
    print(f"{'='*60}")
    for k, v in cfg.__dict__.items():
        print(f"  {k}: {v}")
    print(f"  n_patches: {cfg.n_patches}, n_tokens: {cfg.n_tokens}")

    trainer = FASCLTrainer(cfg)
    n_params = sum(p.numel() for p in trainer.model.parameters())
    print(f"\nModel parameters: {n_params:,} ({n_params / 1e6:.2f}M)")
    print(f"{'='*60}\n")

    if args.checkpoint:
        trainer.load_checkpoint(args.checkpoint)
        print(f"Resumed from {args.checkpoint}")

    if args.mode in ("train", "full"):
        print("Preparing data...")
        if args.use_synthetic:
            raw = make_synthetic_ticker_data(args.n_tickers, args.n_days, args.seed)
        else:
            from fascl.data import load_ticker_data
            raw = load_ticker_data(args.data_path)

        dataset = FASCLDataset(raw, T=cfg.T, H=cfg.H)
        print(f"  Total samples: {len(dataset):,}")

        # Temporal split: train 2010–2022, val 2023, test 2024
        train_dates = {f"{y}-{m:02d}" for y in range(2010, 2023) for m in range(1, 13)}
        val_dates   = {f"{y}-{m:02d}" for y in [2023] for m in range(1, 13)}
        train_idx, val_idx = [], []
        for i, s in enumerate(dataset.samples):
            ym = s["date"][:7]
            if ym in train_dates:
                train_idx.append(i)
            elif ym in val_dates:
                val_idx.append(i)

        if not val_idx:
            # fallback: random 90/10 if no 2023 data
            all_idx = np.arange(len(dataset))
            np.random.shuffle(all_idx)
            split = int(len(all_idx) * 0.9)
            train_idx, val_idx = all_idx[:split].tolist(), all_idx[split:].tolist()

        train_loader = create_dataloader(
            dataset, cfg.batch_size, cfg.steps_per_epoch,
            num_workers=0, subset_indices=train_idx,
        )
        val_loader = create_dataloader(
            dataset, min(cfg.batch_size, 1024), min(50, cfg.steps_per_epoch),
            num_workers=0, subset_indices=val_idx,
        )

        print(f"  Train: {len(train_idx):,} samples, Val: {len(val_idx):,} samples\n")

        best_val = float("inf")
        for epoch in range(1, cfg.epochs + 1):
            train_loss = trainer.train_epoch(train_loader)
            val_loss = trainer.evaluate(val_loader)
            lr = trainer.scheduler.get_last_lr()[0]
            print(f"Epoch {epoch:3d}/{cfg.epochs}  "
                  f"Train: {train_loss:.6f}  Val: {val_loss:.6f}  LR: {lr:.2e}")
            if val_loss < best_val:
                best_val = val_loss
                ckpt_dir = ROOT / "checkpoints"
                ckpt_dir.mkdir(exist_ok=True)
                trainer.save_checkpoint(str(ckpt_dir / "fascl_best.pt"), epoch, train_loss, val_loss)
            if epoch % 10 == 0:
                ckpt_dir = ROOT / "checkpoints"
                ckpt_dir.mkdir(exist_ok=True)
                trainer.save_checkpoint(str(ckpt_dir / f"fascl_epoch_{epoch}.pt"), epoch, train_loss, val_loss)

    if args.mode in ("train", "full") and args.data_path and not args.use_synthetic:
        # Save test set indices for later evaluation
        test_dates = {f"{y}-{m:02d}" for y in [2024] for m in range(1, 13)}
        test_idx = [i for i, s in enumerate(dataset.samples) if s["date"][:7] in test_dates]
        if test_idx:
            import json
            (ROOT / "checkpoints").mkdir(exist_ok=True)
            with open(ROOT / "checkpoints" / "test_indices.json", "w") as f:
                json.dump(test_idx, f)
            print(f"  Saved {len(test_idx):,} test indices")

    if args.mode in ("eval", "full"):
        print("\n" + "=" * 60)
        print("Evaluation")
        print("=" * 60)

        if args.use_synthetic:
            raw_test = make_synthetic_ticker_data(
                min(200, args.n_tickers), min(500, args.n_days), args.seed + 100,
            )
        elif args.data_path:
            from fascl.data import load_ticker_data
            raw_test = load_ticker_data(args.data_path)
        else:
            print("No data for evaluation")
            return

        # Use temporal test set (2024) if available, else random sample
        import json
        test_idx_path = ROOT / "checkpoints" / "test_indices.json"
        if test_idx_path.exists():
            with open(test_idx_path) as f:
                test_idx = json.load(f)
            eval_dataset = FASCLDataset(raw_test, T=cfg.T, H=cfg.H)
            n_eval = len(test_idx)
            print(f"  Using temporal test set (2024): {n_eval:,} samples")
            all_idx = np.array(test_idx)
        else:
            eval_dataset = FASCLDataset(raw_test, T=cfg.T, H=cfg.H)
            n_eval = len(eval_dataset)
            print(f"  Total eval samples: {n_eval:,}")
            all_idx = np.arange(n_eval)
            np.random.shuffle(all_idx)

        n_q = min(2000, n_eval // 2)
        n_c = min(5000, n_eval)

        q_idx = all_idx[:n_q].tolist()
        c_idx = all_idx[:n_c].tolist()

        q_samples = [eval_dataset[i] for i in q_idx]
        c_samples = [eval_dataset[i] for i in c_idx]

        print(f"  Query: {len(q_samples)}, Corpus: {len(c_samples)}")

        evaluator = Evaluator(cfg, device)
        q_x = torch.stack([torch.from_numpy(s["x"]) for s in q_samples]).float().transpose(1, 2)
        q_future = torch.stack([torch.from_numpy(s["future_returns"]) for s in q_samples]).float()
        c_x = torch.stack([torch.from_numpy(s["x"]) for s in c_samples]).float().transpose(1, 2)
        c_future = torch.stack([torch.from_numpy(s["future_returns"]) for s in c_samples]).float()

        q_z = evaluator.compute_embeddings(trainer.model, q_x)
        c_z = evaluator.compute_embeddings(trainer.model, c_x)

        results = evaluator.evaluate_retrieval(q_z, c_z, q_future, c_future)

        print(f"\n{'='*60}")
        print("Results")
        print(f"{'='*60}")
        categories = ["TC", "FRC", "IC"]
        fmt_map = {"TC": "{:.2f}%", "FRC": "{:.4f}", "IC": "{:.4f}"}

        for cat in categories:
            items = {k: v for k, v in results.items() if k.startswith(cat + "@")}
            if not items:
                continue
            horizons = sorted(set(int(k.split("_")[1].replace("d", "")) for k in items if "_" in k))
            ks = sorted(set(int(k.split("@")[1].split("_")[0]) for k in items))
            print(f"\n  {cat}@K:")
            print(f"    {'K':>6}", "".join(f"  {h:>6}d" for h in horizons))
            for k in ks:
                row = f"    {k:>6}"
                for h in horizons:
                    key = f"{cat}@{k}_{h}d"
                    val = results.get(key, float("nan"))
                    if isinstance(val, float):
                        row += f"  {fmt_map[cat].format(val):>8}"
                    else:
                        row += f"  {val:>8}"
                print(row)

        sp = {k: v for k, v in results.items() if k.startswith("SP")}
        if sp:
            print(f"\n  SP@K:")
            for k, v in sp.items():
                print(f"    {k}: {v:.2f}%")
        print(f"\n{'='*60}")

    print("\nDone!")


if __name__ == "__main__":
    main()
