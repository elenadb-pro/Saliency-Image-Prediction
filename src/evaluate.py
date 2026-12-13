"""
Evaluation loop.
"""
import torch

from src.losses import build_criterion
from src.metrics import evaluate_batch
from src.model import unwrap_prediction


@torch.no_grad()
def evaluate(model, loader, criterion, device, with_metrics=True):
    """
    Runs the model over `loader` and returns {"cc", "sim", "kldiv", "loss"}, each averaged over
    all images. "loss" is `criterion` applied to the final (fused) saliency map.

    with_metrics=False computes only the loss (much faster, because the metrics are computed
    image by image on the CPU); the training loop uses it for the per-epoch validation.

    If the loader's dataset was built with return_mask=True (the validation and MIT1003 datasets),
    each batch is (images, targets, masks) and the metrics are computed on real image content only,
    excluding letterbox padding. Batches without a mask are scored on the full canvas.
    """
    model.eval()
    total_loss, n = 0.0, 0
    sums = {"cc": 0.0, "sim": 0.0, "kldiv": 0.0}

    for batch in loader:
        images, targets = batch[0].to(device), batch[1].to(device)

        fused, _ = unwrap_prediction(model(images))
        bs = images.size(0)
        total_loss += criterion(fused, targets).item() * bs
        n += bs

        if with_metrics:
            masks = batch[2].squeeze(1).numpy() if len(batch) == 3 else None
            batch_metrics = evaluate_batch(fused.squeeze(1).cpu().numpy(),
                                           targets.squeeze(1).cpu().numpy(), masks=masks)
            for k, v in batch_metrics.items():
                sums[k] += v * len(images)

    results = {"loss": total_loss / n}
    if with_metrics:
        results = {**{k: v / n for k, v in sums.items()}, **results}
    return results


def evaluate_mit1003(model, config: dict, device):
    """
    Evaluates on MIT1003, a dataset the model never trained on, with the same evaluate() used for
    the SALICON validation set. Returns None (with a message) if config["data"]["mit1003_root"]
    is not set.
    """
    from src.data import get_mit1003_loader

    loader = get_mit1003_loader(config)
    if loader is None:
        print("config['data']['mit1003_root'] is not set, skipping MIT1003 evaluation.")
        return None
    return evaluate(model, loader, build_criterion(config), device)
