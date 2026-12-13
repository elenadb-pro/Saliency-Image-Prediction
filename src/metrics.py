"""
Evaluation metrics for saliency prediction: CC, SIM and KLDiv.

The functions take numpy arrays for a SINGLE image. Higher is better for CC and SIM,
lower is better for KLDiv.
"""
import numpy as np

EPS = 1e-8


def _normalize01(x):
    x = x - x.min()
    return x / (x.max() + EPS)


def _normalize_to_distribution(x):
    x = x.astype(np.float64)
    return x / (x.sum() + EPS)


def cc(pred, target):
    """Pearson correlation coefficient between the two maps."""
    pred = pred.flatten().astype(np.float64)
    target = target.flatten().astype(np.float64)
    pred = pred - pred.mean()
    target = target - target.mean()
    return (pred * target).sum() / (np.sqrt((pred ** 2).sum() * (target ** 2).sum()) + EPS)


def sim(pred, target):
    """Similarity: overlap of the two maps after normalizing each to sum to 1."""
    p = _normalize_to_distribution(_normalize01(pred))
    g = _normalize_to_distribution(_normalize01(target))
    return np.minimum(p, g).sum()


def kldiv(pred, target):
    """KL(target || pred) after normalizing each map to sum to 1."""
    p = _normalize_to_distribution(_normalize01(pred))
    g = _normalize_to_distribution(_normalize01(target))
    return (g * np.log(g / (p + EPS) + EPS)).sum()


def evaluate_batch(preds, targets, masks=None):
    """
    preds, targets: numpy arrays [B, H, W]. Returns {"cc", "sim", "kldiv"}, each the mean over
    the batch.

    masks: optional [B, H, W] array, 1 = real image content, 0 = letterbox padding. When given,
    every metric is computed on the real-content pixels only, so the padding border (blank image,
    all-zero target) does not inflate the scores.
    """
    values = {"cc": [], "sim": [], "kldiv": []}
    for i, (p, g) in enumerate(zip(preds, targets)):
        if masks is not None:
            valid = masks[i] > 0
            p, g = p[valid], g[valid]
        values["cc"].append(cc(p, g))
        values["sim"].append(sim(p, g))
        values["kldiv"].append(kldiv(p, g))
    return {k: float(np.mean(v)) for k, v in values.items()}
