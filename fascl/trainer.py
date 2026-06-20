import math
from pathlib import Path

import torch
from tqdm import tqdm

from fascl.config import FASCLConfig
from fascl.model import FASCLEncoder
from fascl.loss import SoftContrastiveLoss


class FASCLTrainer:
    def __init__(self, cfg: FASCLConfig):
        self.cfg = cfg
        self.device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
        self.model = FASCLEncoder(cfg).to(self.device)

        if cfg.compile_model and hasattr(torch, "compile"):
            _triton_ok = False
            try:
                import triton
                _triton_ok = True
            except ImportError:
                pass
            if _triton_ok:
                try:
                    self.model = torch.compile(self.model, mode="default")
                except Exception:
                    pass

        self.loss_fn = SoftContrastiveLoss(tau=cfg.tau, tau_t=cfg.tau_t)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=cfg.lr,
            betas=(cfg.beta1, cfg.beta2),
            weight_decay=cfg.weight_decay,
        )

        total_steps = cfg.epochs * cfg.steps_per_epoch
        warmup_steps = cfg.warmup_epochs * cfg.steps_per_epoch
        self.scheduler = CosineWarmupLR(
            self.optimizer,
            warmup_steps=warmup_steps,
            total_steps=total_steps,
            min_lr=cfg.min_lr,
        )

        self.scaler = torch.amp.GradScaler("cuda", enabled=(cfg.use_amp and self.device.type == "cuda"))

    def train_epoch(self, dataloader) -> float:
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        pbar = tqdm(dataloader, desc="Training", leave=False)
        for batch in pbar:
            x = batch["x"].to(self.device, non_blocking=True)
            future_returns = batch["future_returns"].to(self.device, non_blocking=True)
            x = x.transpose(1, 2)

            self.optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=(self.cfg.use_amp and self.device.type == "cuda")):
                z = self.model(x)
                loss = self.loss_fn(z, future_returns)

            if torch.isnan(loss) or torch.isinf(loss):
                pbar.set_postfix(loss="nan")
                continue

            if self.device.type == "cuda":
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                self.optimizer.step()
            self.scheduler.step()
            total_loss += loss.item()
            num_batches += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{self.scheduler.get_last_lr()[0]:.2e}")

        return total_loss / max(num_batches, 1)

    @torch.no_grad()
    def evaluate(self, dataloader) -> float:
        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        for batch in dataloader:
            x = batch["x"].to(self.device, non_blocking=True)
            future_returns = batch["future_returns"].to(self.device, non_blocking=True)
            x = x.transpose(1, 2)

            with torch.amp.autocast("cuda", enabled=(self.cfg.use_amp and self.device.type == "cuda")):
                z = self.model(x)
                loss = self.loss_fn(z, future_returns)

            if not (torch.isnan(loss) or torch.isinf(loss)):
                total_loss += loss.item()
                num_batches += 1

        return total_loss / max(num_batches, 1)

    def save_checkpoint(self, path: str, epoch: int, train_loss: float, val_loss: float = 0.0):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "train_loss": train_loss,
            "val_loss": val_loss,
            "config": self.cfg,
        }, path)

    def load_checkpoint(self, path: str):
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        return ckpt


class CosineWarmupLR(torch.optim.lr_scheduler._LRScheduler):
    def __init__(self, optimizer, warmup_steps: int, total_steps: int, min_lr: float = 1e-6):
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr = min_lr
        super().__init__(optimizer)

    def get_lr(self):
        step = self.last_epoch
        if step < self.warmup_steps:
            return [base_lr * step / max(1, self.warmup_steps) for base_lr in self.base_lrs]
        progress = (step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        return [self.min_lr + (base_lr - self.min_lr) * cosine_decay for base_lr in self.base_lrs]
