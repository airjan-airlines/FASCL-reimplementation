import torch
import torch.nn.functional as F


class SoftContrastiveLoss(torch.nn.Module):
    def __init__(self, tau: float = 0.01, tau_t: float = 0.05):
        super().__init__()
        self.tau = tau
        self.tau_t = tau_t

    def forward(
        self,
        z: torch.Tensor,
        future_returns: torch.Tensor,
    ) -> torch.Tensor:
        B = z.shape[0]
        device = z.device

        r = future_returns
        r_center = r - r.mean(dim=1, keepdim=True)
        r_norm = r_center.norm(p=2, dim=1, keepdim=True).clamp(min=1e-8)
        r_unit = r_center / r_norm
        C = r_unit @ r_unit.T

        z_norm = F.normalize(z, p=2, dim=1)
        S = z_norm @ z_norm.T

        eye = torch.eye(B, device=device, dtype=torch.bool)
        diag_mask = eye.float()

        T_logits = C * (1.0 - diag_mask) - diag_mask * 1e9
        target = F.softmax(T_logits / self.tau_t, dim=1)

        P_logits = S * (1.0 - diag_mask) - diag_mask * 1e9
        pred_log = F.log_softmax(P_logits / self.tau, dim=1)

        loss = -(target * pred_log).sum(dim=1).mean()
        return loss
