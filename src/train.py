"""
Training loop.

What train() does, in one place:
  - trains for config["train"]["epochs"] epochs and computes the validation loss after every epoch;
  - saves ONLY the weights of the epoch with the best validation loss (overwriting the previous
    best), so there is a single file per run: checkpoints/<run_name>_best.pt;
  - optionally lowers the learning rate with a cosine schedule (train.scheduler: cosine | none);
  - optionally stops early when the validation loss stops improving (train.early_stopping), and
    reports clearly whether and when that happened.

There is no resume: a run that is interrupted starts again from epoch 1.
"""
import math
import sys
import time

import torch
from tqdm import tqdm

from src.evaluate import evaluate
from src.losses import build_criterion, deep_supervision_loss
from src.model import unwrap_prediction
from src.utils import checkpoint_path, get_device, load_weights, save_weights


def get_optimizer(model, config: dict):
    """
    Adam. A model with a pretrained `.encoder` gets two parameter groups: the encoder trains with
    lr * encoder_lr_mult, everything else (decoder, heads) with the full lr. Fine-tuning a pretrained
    encoder at the same rate as a randomly initialized decoder can destroy features that were already
    good. encoder_lr_mult = 1.0 uses a single learning rate for everything.
    """
    train_cfg = config["train"]
    base_lr = train_cfg["lr"]
    weight_decay = train_cfg.get("weight_decay", 0.0)
    encoder_lr_mult = train_cfg.get("encoder_lr_mult", 1.0)

    if train_cfg.get("optimizer", "adam") != "adam":
        raise ValueError(f"Unknown optimizer: {train_cfg['optimizer']!r} (only 'adam' is implemented).")

    if hasattr(model, "encoder") and encoder_lr_mult != 1.0:
        encoder_ids = {id(p) for p in model.encoder.parameters()}
        params = [
            {"params": list(model.encoder.parameters()), "lr": base_lr * encoder_lr_mult},
            {"params": [p for p in model.parameters() if id(p) not in encoder_ids], "lr": base_lr},
        ]
    else:
        params = list(model.parameters())
    return torch.optim.Adam(params, lr=base_lr, weight_decay=weight_decay)


def get_scheduler(optimizer, config: dict):
    """
    config["train"]["scheduler"]: "cosine" or "none" (null/false also mean none).

    "cosine": the learning rate rises linearly over `warmup_epochs`, then follows a half cosine
    down to `min_lr_ratio` times its starting value at the last epoch. It is stepped once per
    epoch and depends on train.epochs, so a run that stops early never reaches the low-LR end.
    Returns None for "none": the learning rate stays constant.
    """
    train_cfg = config["train"]
    kind = train_cfg.get("scheduler") or "none"
    if kind == "none":
        return None
    if kind != "cosine":
        raise ValueError(f"Unknown scheduler {kind!r}. Choose 'cosine' or 'none'.")

    total_epochs = train_cfg["epochs"]
    warmup_epochs = train_cfg.get("warmup_epochs", 0)
    min_lr_ratio = train_cfg.get("min_lr_ratio", 0.01)

    def lr_factor(epoch):  # epoch = number of epochs already completed
        if warmup_epochs > 0 and epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / max(total_epochs - warmup_epochs, 1)
        progress = min(max(progress, 0.0), 1.0)
        return min_lr_ratio + (1 - min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)


def train_one_epoch(model, loader, optimizer, criterion, device, aux_weight=1.0):
    """One pass over the training set. Returns the mean training loss (including the auxiliary
    deep-supervision term for the fusion models)."""
    model.train()
    total_loss = 0.0
    for images, targets in tqdm(loader, desc="train", leave=False, disable=not sys.stderr.isatty()):
        images, targets = images.to(device), targets.to(device)

        optimizer.zero_grad()
        fused, aux = unwrap_prediction(model(images))
        loss = deep_supervision_loss(criterion, fused, aux, targets, aux_weight=aux_weight)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
    return total_loss / len(loader.dataset)


def train(model, train_loader, val_loader, config: dict):
    """
    Returns (model, history, summary).

    history: per-epoch lists "train_loss", "val_loss", "lr". (CC / SIM / KLDiv are computed only in the
        final evaluation, not every epoch.)
        val_loss is the loss of the final (fused) saliency map on the validation set. It decides which
        weights are saved and drives early stopping. train_loss also includes the auxiliary
        deep-supervision term of the fusion models, so for those models it is not directly comparable
        with val_loss.

    summary: what happened, for logs and result files: epochs_planned, epochs_run, best_epoch,
        best_val_loss, early_stopping (on/off), patience, stopped_early (True only if early stopping
        actually ended the run), stop_epoch, weights_path, train_seconds.

    The returned model holds the BEST weights (those saved to summary["weights_path"]), not the
    weights of the last epoch.
    """
    device = get_device()
    model.to(device)

    train_cfg = config["train"]
    epochs = train_cfg["epochs"]
    optimizer = get_optimizer(model, config)
    scheduler = get_scheduler(optimizer, config)
    criterion = build_criterion(config)
    aux_weight = train_cfg.get("aux_weight", 1.0)

    use_early_stopping = bool(train_cfg.get("early_stopping", False))
    patience = int(train_cfg.get("early_stopping_patience", 7))
    min_delta = train_cfg.get("early_stopping_min_delta", 1e-4)
    weights_path = checkpoint_path(config)

    print(f"Training for up to {epochs} epochs | loss: {criterion.loss_type} | "
          f"LR scheduler: {train_cfg.get('scheduler') or 'none'} | "
          f"early stopping: " + (f"ON (patience {patience})" if use_early_stopping else "OFF"))
    print(f"Best weights will be saved to {weights_path}")

    history = {"train_loss": [], "val_loss": [], "lr": []}
    best_val_loss, best_epoch, epochs_without_improvement = float("inf"), 0, 0
    stopped_early, stop_epoch = False, None
    start = time.time()

    for epoch in range(1, epochs + 1):
        lr = optimizer.param_groups[-1]["lr"]  # decoder learning rate used in this epoch
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, aux_weight)
        val_loss = evaluate(model, val_loader, criterion, device, with_metrics=False)["loss"]

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["lr"].append(lr)

        improved = val_loss < best_val_loss - min_delta
        if improved:
            best_val_loss, best_epoch, epochs_without_improvement = val_loss, epoch, 0
            save_weights(model, weights_path)  # overwrites the previous best
            note = "  * best so far, weights saved"
        else:
            epochs_without_improvement += 1
            note = (f"  no improvement for {epochs_without_improvement}/{patience} epochs"
                    if use_early_stopping else "  no improvement")

        print(f"Epoch {epoch:>3}/{epochs} | train_loss {train_loss:.4f} | val_loss {val_loss:.4f} | "
              f"lr {lr:.2e} |{note}", flush=True)

        if scheduler is not None:
            scheduler.step()

        if use_early_stopping and epochs_without_improvement >= patience:
            stopped_early, stop_epoch = True, epoch
            break

    if best_epoch == 0:  # validation loss never improved (e.g. NaN): keep the last weights anyway
        save_weights(model, weights_path)
        best_epoch = len(history["val_loss"])
        print("WARNING: the validation loss never improved; saved the weights of the last epoch.")

    epochs_run = len(history["train_loss"])
    print("=" * 78)
    if stopped_early:
        print(f"EARLY STOPPING TRIGGERED at epoch {stop_epoch}/{epochs}: validation loss did not improve "
              f"for {patience} epochs.")
        print(f"Best epoch: {best_epoch} (val_loss {best_val_loss:.4f}); its weights are saved.")
    elif use_early_stopping:
        print(f"Early stopping did NOT trigger: all {epochs} epochs were run "
              f"(the validation loss never went {patience} epochs in a row without improving).")
        print(f"Best epoch: {best_epoch} (val_loss {best_val_loss:.4f}); its weights are saved.")
    else:
        print(f"Early stopping is OFF: all {epochs} epochs were run.")
        print(f"Best epoch: {best_epoch} (val_loss {best_val_loss:.4f}); its weights are saved.")
    print("=" * 78)

    load_weights(model, weights_path, device)  # hand back the best weights, not the last epoch's

    summary = {
        "epochs_planned": epochs,
        "epochs_run": epochs_run,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "early_stopping": use_early_stopping,
        "patience": patience if use_early_stopping else None,
        "stopped_early": stopped_early,
        "stop_epoch": stop_epoch,
        "weights_path": str(weights_path),
        "train_seconds": round(time.time() - start, 1),
    }
    return model, history, summary
