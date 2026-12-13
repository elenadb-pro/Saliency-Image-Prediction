#!/bin/bash
# One-time environment setup for ClusterFIT. Installs exactly what requirements.txt pins.
#
# Run it from the project root, on a GPU compute node (inside an interactive Slurm job), so the
# virtualenv is built with the same OS / Python as the nodes that will run your training jobs:
#
#   srun --partition=gpu --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=01:00:00 --pty $SHELL
#   cd ~/saliency_project && bash cluster/setup_env.sh
#
# Safe to re-run: it reuses .venv and only installs what is missing.
set -euo pipefail
cd "$(dirname "$0")/.."

[ -f requirements.txt ] || { echo "requirements.txt not found in $(pwd)"; exit 1; }

PY="${PYTHON:-python3}"
"$PY" - <<'PYEOF'
import sys
v = sys.version_info
print("python:", sys.version.split()[0])
# torch==2.3.0 / numpy==1.26.4 (requirements.txt) support Python 3.9 - 3.12.
if not ((3, 9) <= (v.major, v.minor) <= (3, 12)):
    sys.exit("Need Python 3.9-3.12 for the pinned requirements. Look for one with "
             "`module avail Python` and `module load <it>` (or set PYTHON=/path/to/python3.x), then re-run.")
PYEOF

[ -d .venv ] || "$PY" -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip

# The default PyPI torch wheels for Linux x86_64 bundle their own CUDA runtime; only the node's
# NVIDIA driver is needed.
python -m pip install -r requirements.txt

# timm downloads its pretrained weights through huggingface_hub. timm 1.0.3 is older than
# huggingface_hub 1.0, so keep it below 1.0 (otherwise timm may report the package as "not installed").
python -m pip install -c requirements.txt "huggingface_hub<1.0" safetensors

# Notebook tooling: papermill for headless batch runs, jupyterlab/ipykernel for interactive use.
# requirements.txt is used as a constraints file so these cannot change your pinned versions.
python -m pip install -c requirements.txt papermill jupyterlab ipykernel

echo "---- sanity check ----"
python - <<'PYEOF'
import torch
print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
else:
    print("WARNING: no GPU visible - are you inside a GPU job?")
PYEOF

echo "---- internet access from this node (HTTP code; 000 = unreachable) ----"
for u in https://pypi.org https://huggingface.co https://download.pytorch.org; do
    printf "%-32s " "$u"; curl -s -o /dev/null -w "%{http_code}\n" --max-time 15 "$u" || true
done
echo "(pretrained weights come from huggingface.co; if it shows 000, see the guide: copy ~/.cache/huggingface from your PC)"

echo "---- pretrained weights (cached in ~/.cache, needed by model.pretrained: true) ----"
python cluster/prefetch_weights.py || echo "prefetch failed - see the message above."

echo "---- project checks ----"
python cluster/check_setup.py || echo "check_setup reported problems (data may simply not be uploaded yet)."
echo "Done. Activate later with:  source .venv/bin/activate"
