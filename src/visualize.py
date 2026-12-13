"""
Plots and tables for training curves and qualitative comparisons of predicted vs. ground-truth
saliency maps.
"""
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.ticker import MaxNLocator

from src.data import IMAGENET_MEAN, IMAGENET_STD
from src.model import unwrap_prediction


def plot_training_curves(history: dict, training: dict = None, figsize=(12, 4)):
    """
    Left: training and validation loss per epoch. Right: the learning rate per epoch (shows whether
    the scheduler was on).

    If `training` (the "training" part of summary.json) is given, the best epoch is marked with a
    green dashed line and, if early stopping ended the run, the stopping epoch with a red dashed line.
    """
    epochs = list(range(1, len(history["train_loss"]) + 1))
    fig, (ax_loss, ax_lr) = plt.subplots(1, 2, figsize=figsize)

    ax_loss.plot(epochs, history["train_loss"], label="train loss", marker="o", markersize=3)
    ax_loss.plot(epochs, history["val_loss"], label="val loss", marker="o", markersize=3)
    ax_loss.set_xlabel("epoch")
    ax_loss.set_ylabel("loss")
    ax_loss.set_title("Training / validation loss")
    ax_loss.grid(alpha=0.3)

    ax_lr.plot(epochs, history["lr"], color="tab:purple", marker="o", markersize=3)
    ax_lr.set_xlabel("epoch")
    ax_lr.set_ylabel("learning rate")
    ax_lr.set_title("Learning rate (decoder)")
    ax_lr.grid(alpha=0.3)

    for ax in (ax_loss, ax_lr):
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))  # whole epochs only

    if training:
        for ax in (ax_loss, ax_lr):
            ax.axvline(training["best_epoch"], color="green", linestyle="--", alpha=0.7,
                       label=f"best epoch ({training['best_epoch']})")
            if training.get("stopped_early"):
                ax.axvline(training["stop_epoch"], color="red", linestyle="--", alpha=0.7,
                           label=f"early stop ({training['stop_epoch']})")
    ax_loss.legend()
    fig.tight_layout()
    return fig


def print_metrics_table(metrics: dict, title: str = "Results"):
    """Small aligned text table of CC / SIM / KLDiv / loss."""
    print(f"\n{title}")
    print("-" * len(title))
    for key, label in [("cc", "CC"), ("sim", "SIM"), ("kldiv", "KLDiv"), ("loss", "Loss")]:
        if key in metrics:
            print(f"  {label:<6s}: {metrics[key]:.4f}")


def _denormalize_image(img_tensor: torch.Tensor) -> np.ndarray:
    """Undo ImageNet normalization for display. img_tensor: [3, H, W]."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (img_tensor.cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


@torch.no_grad()
def show_predictions(model, dataset, device, n_samples: int = 4, indices=None, figsize_per_row=(12, 3)):
    """
    Grid with one row per sample: image | ground truth | predicted saliency map | overlay.

    dataset: a SaliencyDataset (indexed directly, not a DataLoader).
    indices: dataset indices to show; by default `n_samples` evenly spaced ones, so the figure is
    not just the first few images.
    """
    model.to(device)
    model.eval()

    if indices is None:
        indices = np.linspace(0, len(dataset) - 1, n_samples, dtype=int)
    n_samples = len(indices)

    fig, axes = plt.subplots(n_samples, 4, figsize=(figsize_per_row[0], figsize_per_row[1] * n_samples))
    if n_samples == 1:
        axes = axes[np.newaxis, :]
    for ax, title in zip(axes[0], ["Image", "Ground truth", "Prediction", "Overlay"]):
        ax.set_title(title, fontsize=12)

    for row, idx in enumerate(indices):
        item = dataset[idx]            # (image, map) or (image, map, mask); the mask is not needed here
        image, target = item[0], item[1]
        fused, _ = unwrap_prediction(model(image.unsqueeze(0).to(device)))
        pred_map = fused[0, 0].cpu().numpy()

        img_np = _denormalize_image(image)
        axes[row, 0].imshow(img_np)
        axes[row, 1].imshow(target.squeeze().numpy(), cmap="hot")
        axes[row, 2].imshow(pred_map, cmap="hot")
        axes[row, 3].imshow(img_np)
        axes[row, 3].imshow(pred_map, cmap="jet", alpha=0.5)
        for col in range(4):
            axes[row, col].axis("off")

    fig.tight_layout()
    return fig
