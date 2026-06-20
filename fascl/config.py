from dataclasses import dataclass, field
from typing import Literal


@dataclass
class FASCLConfig:
    # Input data
    T: int = 64
    F: int = 6
    H: int = 64

    # Patch embedding
    patch_size: int = 4
    d_model: int = 384

    # Transformer
    n_blocks: int = 8
    n_heads: int = 8
    ffn_ratio: int = 4
    dropout: float = 0.0

    # Loss
    tau: float = 0.01
    tau_t: float = 0.05

    # Training
    batch_size: int = 4096
    epochs: int = 50
    steps_per_epoch: int = 300
    lr: float = 1e-3
    min_lr: float = 1e-6
    warmup_epochs: int = 5
    weight_decay: float = 0.05
    beta1: float = 0.9
    beta2: float = 0.999
    grad_clip: float = 1.0
    use_amp: bool = True

    # Data
    data_path: str = ""
    min_ticker_bars: int = 256
    num_workers: int = 4
    prefetch_factor: int = 2

    # Evaluation
    eval_top_ks: tuple = field(default_factory=lambda: (1, 5, 10, 20))
    eval_horizons: tuple = field(default_factory=lambda: (1, 5, 20, 60))

    # System
    seed: int = 42
    device: str = "cuda"
    compile_model: bool = True

    @property
    def n_patches(self) -> int:
        return self.T // self.patch_size

    @property
    def d_ffn(self) -> int:
        return self.d_model * self.ffn_ratio

    @property
    def n_tokens(self) -> int:
        return self.n_patches + 1
