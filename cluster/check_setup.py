"""
Environment and data checks for ClusterFIT (and any other machine).

Run from the project root:   python cluster/check_setup.py

check_all() front-loads the failure modes that otherwise show up late and confusingly: a missing
package, a CPU-only torch build or no visible GPU (training "works" but is ~40x slower), a timm that cannot download its
pretrained weights, or a dataset folder with the wrong layout. It takes a few seconds.
"""
import importlib
import shutil
import sys
from pathlib import Path

# (module, pip name, why it is needed, hard requirement)
REQUIREMENTS = [
    ("torch", "torch", "everything", True),
    ("torchvision", "torchvision", "data transforms", True),
    ("PIL", "pillow", "image loading", True),
    ("timm", "timm", "encoder backbones", True),
    ("huggingface_hub", "huggingface-hub", "timm downloads pretrained weights through it", True),
    ("numpy", "numpy", "everything", True),
    ("pandas", "pandas", "result tables in the notebook", True),
    ("yaml", "pyyaml", "config loading", True),
    ("tqdm", "tqdm", "progress bars", True),
    ("matplotlib", "matplotlib", "training curves and figures", False),
]


def check_python() -> bool:
    ok = sys.version_info >= (3, 9)
    print(f"  [{'PASS' if ok else 'FAIL'}] python {sys.version_info.major}."
          f"{sys.version_info.minor} (need >= 3.9)")
    return ok


def check_packages() -> bool:
    missing_hard, missing_soft = [], []
    for module, pip_name, why, hard in REQUIREMENTS:
        try:
            importlib.import_module(module)
            status, mark = "PASS", ""
        except ImportError:
            status = "FAIL" if hard else "WARN"
            mark = f"  <- pip install {pip_name}"
            (missing_hard if hard else missing_soft).append(pip_name)
        print(f"  [{status}] {module:<16} {why}{mark}")

    if missing_soft:
        print(f"\n  Optional missing: {' '.join(missing_soft)}")
    if missing_hard:
        print(f"\n  Install the required ones:\n    pip install {' '.join(missing_hard)}")
    return not missing_hard


def check_timm_hub() -> bool:
    """
    timm 1.0.x imports huggingface_hub inside a try/except and, if ANY name it needs is missing (e.g. a
    huggingface_hub release newer than this timm), silently disables Hugging Face support. Building a
    model with pretrained=True then fails with a misleading "package not installed" error even though
    the package is installed. Detect that here, before a training job does.
    """
    try:
        from timm.models import _hub
    except ImportError:
        return True  # timm itself is missing; check_packages already reports that
    if getattr(_hub, "_has_hf_hub", True):  # attribute absent in some timm versions -> assume fine
        print("  [PASS] timm can use huggingface_hub (pretrained weights downloadable)")
        return True
    print("  [FAIL] timm cannot use the installed huggingface_hub (version mismatch)")
    print("         pretrained=True would fail. Try:  pip install \"huggingface_hub<1.0\"")
    return False


def check_cuda() -> bool:
    try:
        import torch
    except ImportError:
        print("  [FAIL] torch not installed")
        return False

    if not torch.cuda.is_available():
        print(f"  [FAIL] CUDA unavailable (torch {torch.__version__}, "
              f"built for CUDA {torch.version.cuda})")
        print("         Training on CPU is impractically slow.")
        if torch.version.cuda is None:
            print("         This torch is a CPU-only build: reinstall a CUDA build "
                  "(pip install -r requirements.txt).")
        else:
            print("         This torch is a CUDA build, so the cause is the machine, not the install: no GPU "
                  "is visible here.\n"
                  "         On a cluster frontend this is normal - GPUs exist only inside a GPU job "
                  "(sbatch / srun --gres=gpu:1).")
        return False

    props = torch.cuda.get_device_properties(0)
    vram = props.total_memory / 1e9
    print(f"  [PASS] CUDA {torch.version.cuda}, torch {torch.__version__}")
    print(f"  [PASS] {props.name}, {vram:.1f} GB VRAM, {torch.cuda.device_count()} device(s)")
    if vram < 6:
        print(f"         Under 6 GB - lower data.batch_size (try 8) if you hit OOM "
              f"on the fusion models, which hold three decoders at once.")
    return True


def check_data(config: dict) -> bool:
    """Check the dataset folders by building the same datasets the training code uses (this finds the
    images, pairs them with their maps by file name and stops with a message if none match)."""
    from src.data import SaliencyDataset

    data_cfg = config.get("data", {})
    checks = [("SALICON train", data_cfg.get("salicon_root", ""), "train", "training"),
              ("SALICON val", data_cfg.get("salicon_root", ""), "val", "training"),
              ("MIT1003", data_cfg.get("mit1003_root", ""), "", "MIT1003 evaluation")]
    ok = True
    for label, root, split, blocks in checks:
        try:
            n = len(SaliencyDataset(root, split))
            print(f"  [PASS] {label}: {n} image/map pairs")
        except Exception as e:  # report every problem instead of stopping at the first
            print(f"  [FAIL] {label}: {e}   (blocks {blocks})")
            ok = False
    return ok


def check_all(config: dict = None) -> bool:
    """Run every check. Returns True only if nothing required is missing."""
    print("=" * 66)
    print("ENVIRONMENT")
    print("=" * 66)
    results = [check_python(), check_packages(), check_timm_hub()]
    print("\nCUDA")
    print("-" * 66)
    cuda_ok = check_cuda()

    if config is not None:
        print("\nDATA")
        print("-" * 66)
        results.append(check_data(config))

    scope = "Environment and data" if config is not None else "Environment"
    print("\n" + "=" * 66)
    if all(results) and cuda_ok:
        print(f"{scope} OK, GPU available.")
    elif all(results):
        print(f"{scope} OK, but no CUDA - training would be impractically slow.")
    else:
        print("Fix the FAIL lines above before running anything.")
    print("=" * 66)
    return all(results)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # project root, so `src` imports work
    try:
        from src.utils import load_config
        cfg = load_config("configs/config.yaml")
    except Exception as e:
        cfg = None
        print(f"(could not load configs/config.yaml: {e} - skipping data checks)\n")
    sys.exit(0 if check_all(cfg) else 1)
