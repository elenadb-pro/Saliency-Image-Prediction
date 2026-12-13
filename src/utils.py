"""Shared helpers: config, seeds, run names and paths, saving weights and results."""
import json
import os
import random
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import yaml

from src.model import MODEL_DEFAULTS

LOSSES = ("kldiv_cc", "mse")
SCHEDULERS = ("cosine", "none")


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def load_config(path: str = "configs/config.yaml") -> dict:
    """Load the YAML config file into a dict."""
    with open(path, "r") as f:
        return yaml.safe_load(f)


def apply_overrides(config: dict, model=None, backbone=None, loss=None, use_batchnorm=None,
                    scheduler=None, early_stopping=None, epochs=None, seed=None,
                    run_name=None, lr=None, augment=None, letterbox=None) -> dict:
    """
    Returns a COPY of `config` with the given settings replaced. Arguments left as None keep the
    value from config.yaml. This is how the notebook changes the few settings you tune often
    (model, loss, scheduler, lr, augmentation, ...) without editing the YAML file. `letterbox`
    is data.preserve_aspect_ratio (False = squash the image to a square). It also replaces a null backbone
    with the default backbone of the chosen model.
    """
    cfg = deepcopy(config)
    if model is not None:
        if model not in MODEL_DEFAULTS:
            raise ValueError(f"Unknown model {model!r}. Choose one of {list(MODEL_DEFAULTS)}.")
        cfg["model"]["name"] = model
    if backbone is not None:
        cfg["model"]["backbone"] = backbone
    if loss is not None:
        if loss not in LOSSES:
            raise ValueError(f"Unknown loss {loss!r}. Choose one of {list(LOSSES)}.")
        cfg["train"]["loss"] = loss
    if use_batchnorm is not None:
        cfg["model"]["use_batchnorm"] = bool(use_batchnorm)
    if scheduler is not None:
        if scheduler not in SCHEDULERS:
            raise ValueError(f"Unknown scheduler {scheduler!r}. Choose one of {list(SCHEDULERS)}.")
        cfg["train"]["scheduler"] = scheduler
    if early_stopping is not None:
        cfg["train"]["early_stopping"] = bool(early_stopping)
    if epochs is not None:
        cfg["train"]["epochs"] = int(epochs)
    if seed is not None:
        cfg["seed"] = int(seed)
    if run_name is not None:
        cfg["run_name"] = run_name
    if lr is not None:
        cfg["train"]["lr"] = float(lr)
    if augment is not None:
        cfg["data"]["augment"] = bool(augment)
    if letterbox is not None:
        cfg["data"]["preserve_aspect_ratio"] = bool(letterbox)
    # A null backbone means "the default of the chosen model"; fill it in so that every later
    # use (run name, settings, results) sees the real backbone name. A model without a backbone
    # (unet) always ends up with backbone = None, even if one was given.
    default_backbone = MODEL_DEFAULTS[cfg["model"]["name"]]["backbone"]
    if default_backbone is None or not cfg["model"].get("backbone"):
        cfg["model"]["backbone"] = default_backbone
    return cfg


def run_settings(config: dict) -> dict:
    """The settings that define a run, as one flat dict (saved next to its results)."""
    m, t, d = config["model"], config["train"], config["data"]
    return {
        "run_name": build_run_name(config),
        "model": m["name"],
        "backbone": m.get("backbone"),
        "use_batchnorm": m.get("use_batchnorm", True),
        "loss": t.get("loss", "kldiv_cc"),
        "scheduler": t.get("scheduler") or "none",
        "early_stopping": bool(t.get("early_stopping", False)),
        "epochs": t["epochs"],
        "seed": config["seed"],
        "augment": d.get("augment", True),
        "preserve_aspect_ratio": d.get("preserve_aspect_ratio", True),
    }


def settings_differences(config: dict, summary: dict) -> dict:
    """
    Compares the settings of `config` with those stored in a finished run's summary.json.
    Returns {setting: (value in the saved run, value now)} for every difference; {} = same settings.
    Used to stop a run from silently reusing the weights of an earlier run that has the same name
    but was trained with other settings.
    """
    now = {k: v for k, v in run_settings(config).items() if k != "run_name"}
    now["lr"] = config["train"]["lr"]
    now["early_stopping_patience"] = config["train"].get("early_stopping_patience", 7)
    before = dict(summary["settings"])
    before["lr"] = summary["hyperparameters"]["lr"]
    before["early_stopping_patience"] = summary["hyperparameters"]["early_stopping_patience"]
    return {k: (before.get(k), v) for k, v in now.items() if before.get(k) != v}


def make_run_summary(config: dict, training: dict) -> dict:
    """
    Everything worth knowing about a finished training run, in one dict (saved as summary.json):

      run_name, slurm_job_id
      settings         what was chosen: model, backbone, loss, scheduler, early stopping, epochs, seed, ...
      hyperparameters  numbers that tune the training: batch size, learning rates, loss weights, ...
      training         what happened: epochs run, best epoch, whether early stopping triggered, ...

    `training` is the summary dict returned by src.train.train.
    """
    t, d = config["train"], config["data"]
    return {
        "run_name": build_run_name(config),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "settings": {k: v for k, v in run_settings(config).items() if k != "run_name"},
        "hyperparameters": {
            "batch_size": d["batch_size"],
            "optimizer": t.get("optimizer", "adam"),
            "lr": t["lr"],
            "encoder_lr_mult": t.get("encoder_lr_mult", 1.0),
            "weight_decay": t.get("weight_decay", 0.0),
            "kldiv_weight": t.get("kldiv_weight", 1.0),
            "cc_weight": t.get("cc_weight", 0.5),
            "aux_weight": t.get("aux_weight", 1.0),
            "early_stopping_patience": t.get("early_stopping_patience", 7),
            "early_stopping_min_delta": t.get("early_stopping_min_delta", 1e-4),
        },
        "training": {k: v for k, v in training.items()
                     if k not in ("epochs_planned", "early_stopping", "patience")},  # already above
    }


def print_settings(config: dict) -> None:
    """One readable summary of what this run will do."""
    m, t, d = config["model"], config["train"], config["data"]
    es = (f"on (patience {t.get('early_stopping_patience', 7)})"
          if t.get("early_stopping") else "off")
    rows = [
        ("run name", build_run_name(config)),
        ("model", f"{m['name']}" + (f" / {m['backbone']}" if m.get("backbone") else " (no backbone, from scratch)")
                  + f"  (batchnorm: {m.get('use_batchnorm', True)})"),
        ("loss", t.get("loss", "kldiv_cc")),
        ("epochs", t["epochs"]),
        ("LR scheduler", t.get("scheduler", "none")),
        ("early stopping", es),
        ("data", f"augment={d.get('augment', True)}, letterbox={d.get('preserve_aspect_ratio', True)}, "
                 f"img_size={d['img_size']}, batch_size={d['batch_size']}"),
        ("seed", config["seed"]),
    ]
    for key, value in rows:
        print(f"  {key:<15}: {value}")


# ---------------------------------------------------------------------------
# Reproducibility, device
# ---------------------------------------------------------------------------

def set_seed(seed: int = 42) -> None:
    """Set random seeds everywhere for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Run names and paths
# ---------------------------------------------------------------------------

def build_run_name(config: dict) -> str:
    """
    Name that identifies one training run, e.g. "base_resnet_resnet34_kldiv_cc_bn_seed42" ("unet_kldiv_cc_bn_seed42" for the unet, which has no backbone).
    It names the weights file and the results folder, so runs that differ in these settings never
    overwrite each other. Settings that are NOT in the name (scheduler, early stopping, epochs,
    augmentation, ...) do not get separate files: set `run_name` in config.yaml (or RUN_NAME in the
    notebook) when you change one of those and want to keep both results.
    """
    if config.get("run_name"):
        return str(config["run_name"])
    model_cfg = config["model"]
    parts = [
        model_cfg["name"],
        model_cfg.get("backbone"),  # None for unet: left out of the name
        config["train"].get("loss", "kldiv_cc"),
        "bn" if model_cfg.get("use_batchnorm", True) else "nobn",
        f"seed{config['seed']}",
    ]
    parts = [p for p in parts if p]
    if not config["data"].get("preserve_aspect_ratio", True):
        parts.append("squash")
    return "_".join(parts)


def checkpoint_path(config: dict) -> Path:
    """Where the best weights of this run are stored."""
    return Path(config["train"]["checkpoint_dir"]) / f"{build_run_name(config)}_best.pt"


def run_dir(config: dict) -> Path:
    """Folder holding everything produced by this run: history, metrics, figures."""
    return Path(config.get("results_dir", "results")) / "runs" / build_run_name(config)


# ---------------------------------------------------------------------------
# Weights and results on disk
# ---------------------------------------------------------------------------

def save_weights(model, path) -> None:
    """Save only the model weights (no optimizer state), overwriting any file at `path`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


def load_weights(model, path, device=None):
    """Load weights saved by save_weights into `model`."""
    state = torch.load(path, map_location=device or "cpu", weights_only=True)
    model.load_state_dict(state)
    return model


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    return obj


def save_json(obj, path) -> None:
    """Write a dict/list (numpy values and Paths allowed) as indented JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(_jsonable(obj), f, indent=2)
    print("saved", path)
