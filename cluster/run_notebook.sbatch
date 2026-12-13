#!/bin/bash
# Run project_notebook.ipynb headlessly on one GPU node.
#
# Submit from the project root:
#   mkdir -p logs
#   sbatch cluster/run_notebook.sbatch
#
# One job trains and evaluates ONE model. The notebook's settings can be set from the shell with
# environment variables; this script passes each one that is set to the notebook as a parameter
# (papermill -p), overriding the values written in its settings cell. Anything not set keeps the
# notebook / configs/config.yaml value:
#
#   MODEL=advanced_transformer sbatch cluster/run_notebook.sbatch      # unet | base_resnet | intermediate_fusion | advanced_transformer | vgg_dva
#   LOSS=mse sbatch cluster/run_notebook.sbatch                        # kldiv_cc | mse
#   USE_BATCHNORM=0 sbatch cluster/run_notebook.sbatch                 # decoder without BatchNorm
#   SCHEDULER=none EARLY_STOPPING=0 EPOCHS=60 sbatch cluster/run_notebook.sbatch
#   LR=0.0003 sbatch cluster/run_notebook.sbatch                       # learning rate (write 0.0003, not 3e-4)
#   AUGMENT=0 LETTERBOX=0 sbatch cluster/run_notebook.sbatch           # no flip augmentation / squash instead of letterbox
#   SEED=1 sbatch cluster/run_notebook.sbatch                          # another seed (own weights and results)
#   RUN_NAME=my_experiment sbatch cluster/run_notebook.sbatch          # own name for the weights and results
#   FORCE_RETRAIN=1 sbatch cluster/run_notebook.sbatch                 # train again even if this run already finished
#   RUN_TRAINING=0 sbatch cluster/run_notebook.sbatch                  # evaluate existing weights only
# (also: RUN_EVALUATION, SHOW_PREDICTIONS, REQUIRE_GPU; for true/false settings use 1 or 0)
#
# Resources can be changed too, e.g.:
#   sbatch --time=2-00:00:00 cluster/run_notebook.sbatch               # the gpu partition allows up to 7 days
#   sbatch --gres=gpu:a100_40:1 cluster/run_notebook.sbatch            # a specific GPU model
#
# NOTE: the default partition on ClusterFIT is `fast` (1 minute limit, no GPU), so the GPU partition is
# set explicitly below. GPU model names for --gres: p100_16, v100_32, a100_40, a100_80, l40_48.
#SBATCH --partition=gpu
#SBATCH --job-name=saliency
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export PYTHONUNBUFFERED=1
# Uncomment ONLY if compute nodes cannot reach huggingface.co: pretrained weights are then read from the
# cache in ~/.cache/huggingface instead of the network (the cache must be filled first, see cluster/prefetch_weights.py).
#export HF_HUB_OFFLINE=1

source .venv/bin/activate

echo "job ${SLURM_JOB_ID} on $(hostname), started $(date)"
nvidia-smi || true
python -c "import torch; print('torch', torch.__version__, '| cuda:', torch.cuda.is_available())"

OUT_DIR=results/executed_notebooks
mkdir -p "${OUT_DIR}"

# Environment variables that are set become notebook parameters: "-p NAME value".
PARAMS=()
for name in MODEL BACKBONE LOSS USE_BATCHNORM SCHEDULER EARLY_STOPPING EPOCHS LR AUGMENT LETTERBOX SEED RUN_NAME \
            RUN_TRAINING FORCE_RETRAIN RUN_EVALUATION SHOW_PREDICTIONS REQUIRE_GPU; do
    if [ -n "${!name:-}" ]; then PARAMS+=(-p "$name" "${!name}"); fi
done
echo "notebook parameters: ${PARAMS[*]:-(none)}"

# papermill writes the output notebook cell by cell, so a partial run is still readable if the job
# fails or hits the time limit. Plots and tables end up embedded in that executed copy.
papermill project_notebook.ipynb \
    "${OUT_DIR}/project_notebook_${SLURM_JOB_ID}.ipynb" \
    --kernel python3 --cwd "${SLURM_SUBMIT_DIR}" --log-output --no-progress-bar \
    ${PARAMS[@]+"${PARAMS[@]}"}

echo "finished $(date)"
