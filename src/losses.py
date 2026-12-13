"""
Loss functions for saliency prediction.

Two objectives, selected with config["train"]["loss"]:
  "mse"       plain pixel-wise mean squared error
  "kldiv_cc"  kldiv_weight * KL divergence + cc_weight * (1 - correlation coefficient);
              both terms compare the maps as distributions, which suits saliency targets.

The two loss values are on different scales, so compare runs with the metrics (CC, SIM,
KLDiv), not with the loss.
"""
import torch
import torch.nn as nn

EPS = 1e-8


def _normalize_to_distribution(x):
    """Flatten each map and scale it to sum to 1."""
    x = x.view(x.shape[0], -1)
    return x / (x.sum(dim=1, keepdim=True) + EPS)


def kldiv_loss(pred, target):
    """KL(target || pred) between the normalized maps."""
    pred = _normalize_to_distribution(pred)
    target = _normalize_to_distribution(target)
    return (target * torch.log(target / (pred + EPS) + EPS)).sum(dim=1).mean()


def cc_loss(pred, target):
    """1 - Pearson correlation coefficient (so lower is better, like a loss)."""
    b = pred.shape[0]
    pred = pred.view(b, -1)
    target = target.view(b, -1)
    pred = pred - pred.mean(dim=1, keepdim=True)
    target = target - target.mean(dim=1, keepdim=True)
    numerator = (pred * target).sum(dim=1)
    denominator = torch.sqrt((pred ** 2).sum(dim=1) * (target ** 2).sum(dim=1)) + EPS
    return (1 - numerator / denominator).mean()


class SaliencyLoss(nn.Module):
    def __init__(self, loss_type="kldiv_cc", kldiv_weight=1.0, cc_weight=0.5):
        super().__init__()
        if loss_type not in ("mse", "kldiv_cc"):
            raise ValueError(f"Unknown loss {loss_type!r}. Choose 'mse' or 'kldiv_cc'.")
        self.loss_type = loss_type
        self.kldiv_weight = kldiv_weight
        self.cc_weight = cc_weight
        self.mse = nn.MSELoss()

    def forward(self, pred, target):
        if self.loss_type == "mse":
            return self.mse(pred, target)
        return self.kldiv_weight * kldiv_loss(pred, target) + self.cc_weight * cc_loss(pred, target)


def build_criterion(config: dict) -> SaliencyLoss:
    """SaliencyLoss from config["train"]."""
    train_cfg = config["train"]
    return SaliencyLoss(
        loss_type=train_cfg.get("loss", "kldiv_cc"),
        kldiv_weight=train_cfg.get("kldiv_weight", 1.0),
        cc_weight=train_cfg.get("cc_weight", 0.5),
    )


def deep_supervision_loss(criterion, fused, aux, target, aux_weight=1.0):
    """
    Loss of the fused map plus the averaged loss of the auxiliary (per-branch) maps, as in
    deep supervision (Wang & Shen, DVA, Eq. 9):

        loss = criterion(fused) + aux_weight * mean_over_branches(criterion(aux_map))

    The auxiliary term is averaged, not summed, so its weight does not change with the number
    of branches. For base_resnet `aux` is None and this is just criterion(fused, target).
    aux_weight = 0 trains on the fused map only.
    """
    loss = criterion(fused, target)
    if aux:
        loss = loss + aux_weight * sum(criterion(a, target) for a in aux) / len(aux)
    return loss
