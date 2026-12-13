# Visual saliency prediction

Neural networks that predict **where people look in an image** (a saliency map). Models are trained on
[SALICON](http://salicon.net) and tested on [MIT1003](http://people.csail.mit.edu/tjudd/WherePeopleLook/),
a dataset they never saw during training. Quality is reported with three metrics: **CC** and **SIM**
(higher is better) and **KLDiv** (lower is better).

Everything is run from one notebook, `project_notebook.ipynb`. One run trains and tests **one model**.

## Models

| `model.name` | Description | Default backbone |
|---|---|---|
| `unet` | Classical U-Net: its own convolutional encoder (4 levels + bottleneck, ~31M parameters) and a decoder with skip connections. Trained from scratch, no pretrained weights. | none |
| `base_resnet` | Pretrained ResNet encoder + U-Net decoder (skip connections from every encoder stage) | `resnet34` |
| `intermediate_fusion` | Several encoder stages, each with its own U-Net decoder branch; the branch maps are fused by a learned 1x1 convolution. Trained with deep supervision (every branch map is also scored). | `resnet34` |
| `advanced_transformer` | The fusion model with a hierarchical transformer encoder | `pvt_v2_b0` |
| `vgg_dva` | Replica of *Deep Visual Attention Prediction* (Wang & Shen, 2018): VGG16 conv layers (no pool5), three branches taken at conv3-3, conv4-3 and conv5-3, each decoded by plain deconvolutions (2, 3 and 4 layers, channels halving down to 32, **no skip connections**) into a saliency map; a 1x1 convolution fuses the three maps. Deep supervision on all maps. | `vgg16` |

Differences between `vgg_dva` and the paper: the shared training pipeline is used (Adam, `mse` / `kldiv_cc` loss
instead of cross-entropy, 256x256 input), and `USE_BATCHNORM` is on by default (the paper has no BatchNorm; set it
to `False` for a strict replica). `unet` ignores `BACKBONE` and `pretrained`, and its run names have no backbone
part (`unet_kldiv_cc_bn_seed42`).

## Project structure

```
configs/config.yaml        all settings (paths, model, training, ...)
project_notebook.ipynb     the notebook that runs everything
src/
  data.py                  datasets and data loaders
  model.py                 DoubleConv, UpBlock, the five models, build_model
  losses.py                MSE and KLDiv+CC losses, deep supervision
  metrics.py               CC, SIM, KLDiv
  train.py                 training loop, optimizer, LR scheduler, early stopping
  evaluate.py              evaluation on a dataset
  visualize.py             training curves, example predictions
  utils.py                 config loading, seeds, run names, saving weights/results
cluster/                   files for the ClusterFIT Slurm cluster (see below)
requirements.txt           pinned Python packages
data/                      the datasets (you add them, see below; not part of the code)
checkpoints/               created by training: best weights of each run
results/                   created by the notebook: metrics, histories, figures, tables
```

## Data

Create a `data/` folder in the project root with this layout (the paths are set in `configs/config.yaml`):

```
data/
├── salicon/
│   ├── images/train/*.jpg     images/val/*.jpg
│   └── maps/train/*.png       maps/val/*.png          (saliency maps, single channel)
└── mit1003/
    ├── images/*.jpeg
    └── maps/*.jpeg                                    (fixation maps)
```

Images and maps are paired by file name without extension (a `_fixMap` suffix on the map is ignored).
If a folder is missing or no image/map pairs match, training stops with a clear message.

## Setup

Python 3.9 to 3.12 and a CUDA GPU (training on a CPU is far too slow).

```
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install jupyterlab               # to open the notebook (papermill only for batch runs)
python cluster/check_setup.py        # optional: checks packages, GPU and data folders
```

The encoder starts from ImageNet weights downloaded automatically on first use (needs internet once;
`pretrained: false` in the config trains from scratch).

## Running

**Interactively:** start Jupyter in the project root, open `project_notebook.ipynb`, edit the settings in
section 1 and run all cells.

**Settings** you can change in the notebook's settings cell (or in `configs/config.yaml`; a notebook value
of `None` means "use the config"):

| Setting | Values | Meaning |
|---|---|---|
| `MODEL` | `unet`, `base_resnet`, `intermediate_fusion`, `advanced_transformer`, `vgg_dva` | which model |
| `BACKBONE` | e.g. `resnet34`, `pvt_v2_b0`, `vgg16` | encoder; `None` = default of the model (ignored by `unet`) |
| `LOSS` | `kldiv_cc`, `mse` | training loss |
| `USE_BATCHNORM` | `True`, `False` | BatchNorm layers in the decoder blocks |
| `SCHEDULER` | `cosine`, `none` | learning-rate schedule |
| `EARLY_STOPPING` | `True`, `False` | stop when validation loss stops improving (`patience` in the config) |
| `EPOCHS` | integer | maximum number of epochs (default 15) |
| `LR` | number, e.g. `0.0003` | learning rate of the decoder (the pretrained encoder uses `LR` x `encoder_lr_mult`) |
| `AUGMENT` | `True`, `False` | random horizontal flip of the training images |
| `LETTERBOX` | `True`, `False` | keep the aspect ratio and pad to a square, or squash the image to a square |
| `SEED` | integer | random seed |
| `RUN_NAME` | text | own name for the run's weights and results |

Data preprocessing is set in `configs/config.yaml`: `data.augment` (random horizontal flip, training only)
and `data.preserve_aspect_ratio` (`true` = letterbox padding, `false` = squash to a square).

**What happens during training**

- After every epoch the validation loss is computed on the SALICON validation set. CC, SIM and KLDiv are
  computed once, in the final evaluation of the best weights.
- Only the weights with the best validation loss are kept: `checkpoints/<run>_best.pt` (one file, no resume;
  an interrupted run starts again from the beginning).
- With early stopping on, the log shows how many epochs the validation loss has not improved, and at the end
  states whether early stopping triggered, at which epoch, and which epoch was best.
- A run that already finished is not trained again unless `FORCE_RETRAIN = True`.

**Outputs of a run** (`<run>` = e.g. `base_resnet_resnet34_kldiv_cc_bn_seed42`):

```
checkpoints/<run>_best.pt                 best weights
results/runs/<run>/summary.json           run_name, slurm_job_id, settings, hyperparameters, training outcome
                                          (epochs run, best epoch, early stopping triggered or not, ...)
results/runs/<run>/history.json           per-epoch train loss, validation loss and learning rate
results/runs/<run>/evaluation.json        final CC, SIM, KLDiv, loss on SALICON validation and on MIT1003
results/runs/<run>/*.png                  training curves, example predictions
results/comparison_runs.csv               table of all runs so far
```

The run name contains model, backbone, loss, BatchNorm, seed and `squash` when the aspect ratio is not preserved
(e.g. `base_resnet_resnet34_kldiv_cc_bn_seed42_squash`), so runs that differ in these never overwrite each other. If you change something that is not in the name (scheduler, early stopping, epochs, learning rate,
augmentation, ...), give the run its own `RUN_NAME`. If you forget, the notebook stops with an error that lists
the differing settings instead of silently reusing the old weights (`FORCE_RETRAIN` replaces the old run).

## Runs included in the results

`results/runs/` contains the 63 runs of the project, and `results/comparison_runs.csv` lists them all with their
settings and metrics. Every run trains on SALICON for at most 15 epochs (seed 42 unless stated) and is tested on
the SALICON validation set and on MIT1003.

| Prefix | Runs | What was run |
|---|---|---|
| `m_` | 6 | Default setup of each model: `unet`, `base_resnet` with `resnet34`, `base_resnet` with `resnet18`, `intermediate_fusion`, `advanced_transformer`, `vgg_dva` |
| `a_` | 48 | The 8 single changes below on each of the 6 models above (one change at a time, the rest as in `m_`) |
| `s_` | 2 | `base_resnet` (`resnet34`), default setup, seeds 1 and 2 |
| `c_` | 3 | Combinations of changes (seed 42): `base_resnet` with squash + 6 epochs, squash + no augmentation, squash + no augmentation + 6 epochs |
| `f_` | 4 | Seeds 1 and 2 of `base_resnet` with squash + no augmentation (15 epochs) and with squash + no augmentation + 6 epochs (the final setup) |

The default setup is: `kldiv_cc` loss, BatchNorm in the decoder, cosine learning-rate schedule with learning rate
0.001, early stopping (patience 4), horizontal-flip augmentation, letterbox resizing, 15 epochs.

The 8 single changes (run name `a_<model>_<tag>`):

| Tag | Change |
|---|---|
| `mse` | MSE loss instead of `kldiv_cc` |
| `nobn` | no BatchNorm in the decoder |
| `nosched` | no learning-rate scheduler (constant learning rate) |
| `noearly` | no early stopping (all 15 epochs are trained) |
| `lr3e-4` | learning rate 0.0003 |
| `noaug` | no horizontal flip |
| `squash` | squash to a square instead of letterbox |
| `6ep` | 6 epochs |

For `base_resnet` with `resnet18` the model name in the run is `base_resnet_resnet18` (e.g. `a_base_resnet_resnet18_squash`).

The final model is `c_base_resnet_squash_noaug_6ep` (`base_resnet`, `resnet34`, squash, no augmentation, 6 epochs);
its weights are `checkpoints/c_base_resnet_squash_noaug_6ep_best.pt`.

## Running on ClusterFIT (CTU FIT, Slurm)

GPU jobs are submitted from the frontends `cf-frontend01` / `cf-frontend02` (VPN needed outside the faculty).

1. Copy the project and the `data/` folder to your home on the cluster (once; `scp -r` or `tar` + `scp`).
2. Build the environment once, on a GPU node, so it matches the nodes that will run the jobs:
   ```
   srun --partition=gpu --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=01:00:00 --pty $SHELL
   bash cluster/setup_env.sh
   ```
3. Submit a run (one model per job; a run takes from about 10 min (`base_resnet`) to about 1 h (`unet`) on the cluster GPUs):
   ```
   mkdir -p logs
   sbatch cluster/run_notebook.sbatch
   MODEL=advanced_transformer LOSS=mse sbatch cluster/run_notebook.sbatch    # settings as environment variables
   USE_BATCHNORM=0 EARLY_STOPPING=0 sbatch cluster/run_notebook.sbatch       # true/false settings: 1 or 0
   ```
4. Follow it with `squeue -u $USER` and `tail -f logs/saliency-<jobid>.err` (the notebook's text output goes to
   the `.err` file; the `logs/` folder must exist before submitting, and its files can be deleted any time).
   The executed notebook, **with all plots and tables**, is saved in `results/executed_notebooks/`; the plots
   are also saved as PNG files in `results/runs/<run>/`.

Files in `cluster/`: `setup_env.sh` (creates `.venv`, installs the requirements, caches the pretrained weights),
`check_setup.py` (environment and data check), `prefetch_weights.py` (downloads the encoder weights once),
`run_notebook.sbatch` (the batch job; its header lists all environment variables).

## Evaluating an already trained model

To test saved weights without training again (for example the final model, or weights trained on the cluster
and downloaded):

1. Put the weights file in `checkpoints/`. It must be called `<run name>_best.pt`. The `data/` folder is needed as
   usual (`data/salicon` with both `train` and `val`, and `data/mit1003`).
2. In the settings cell of the notebook, give the run name (the file name without `_best.pt`) and the same
   architecture and preprocessing settings used for training. For the final model
   (`checkpoints/c_base_resnet_squash_noaug_6ep_best.pt`):
   ```
   RUN_TRAINING = False
   RUN_NAME     = "c_base_resnet_squash_noaug_6ep"
   MODEL        = "base_resnet"
   BACKBONE     = "resnet34"
   LETTERBOX    = False          # squash, as in training
   ```
   `MODEL`, `BACKBONE` and `USE_BATCHNORM` must describe the same network as the weights, otherwise loading fails
   with a missing/unexpected keys or size mismatch error. `LETTERBOX` must match the training, otherwise the images are
   prepared differently and the numbers are not comparable.
3. Run all cells. The notebook skips the training, loads the weights and prints CC, SIM and KLDiv on the SALICON
   validation set and on MIT1003. The metrics are saved in `results/runs/<run name>/evaluation.json`, with the
   example predictions as PNG files. Such a run has no `summary.json`, so it is not listed in the table of all runs.

The same on ClusterFIT:
```
RUN_TRAINING=0 RUN_NAME=c_base_resnet_squash_noaug_6ep MODEL=base_resnet BACKBONE=resnet34 LETTERBOX=0 \
    sbatch cluster/run_notebook.sbatch
```
A GPU is recommended (the SALICON validation set has 5,000 images). Without one it works but it is slow
(`REQUIRE_GPU` is `False` in the notebook; set it to `True` to stop instead of running on the CPU). The encoder weights are downloaded once even if they are then replaced by yours; to avoid the
download set `pretrained: false` in `configs/config.yaml` when only evaluating.

## Training on Google Colab

Colab gives a free GPU (Runtime > Change runtime type > GPU). The Colab machine is deleted when the session ends,
so the results must be copied back to Google Drive.

1. In Google Drive, upload the project folder as `saliency_project` (`src/`, `configs/`, `cluster/`,
   `project_notebook.ipynb`, `requirements.txt`; without `data/`) and, next to it, the datasets as `data.zip`
   (containing the folders `salicon/` and `mit1003/` with the layout of the Data section; if you zipped the `data/`
   folder itself, so that the zip contains `data/salicon/...`, unpack it with `-d .` in step 3 instead of `-d data`).
2. Open `project_notebook.ipynb` from Drive with Google Colaboratory and select the GPU runtime.
3. Add a code cell at the top of the notebook and run it. It copies the project to the fast local disk, unpacks the
   data and installs the packages that Colab does not have (Colab already provides PyTorch, so `requirements.txt` is
   not installed):
   ```
   from google.colab import drive
   drive.mount("/content/drive")

   !cp -r /content/drive/MyDrive/saliency_project /content/saliency_project
   %cd /content/saliency_project
   !unzip -q /content/drive/MyDrive/data.zip -d data          # zip with salicon/ and mit1003/ at the top level
   !ls data/salicon/images                                    # must show: train  val
   !pip install -q timm==1.0.3 "huggingface-hub<1.0"
   !python cluster/check_setup.py
   ```
4. Edit the settings in section 1 and run all cells. Check that the runtime has a GPU (with `REQUIRE_GPU = True` the notebook stops with a clear message if it has none;
   with `False`, as in the submitted notebook, it would run on the CPU, which is very slow). To only evaluate a model, copy its weights to `checkpoints/` first and use the settings of the previous section.
5. Add a code cell at the end and run it, to keep the results:
   ```
   !cp -r checkpoints results /content/drive/MyDrive/saliency_project/
   ```

Colab can disconnect an idle or long session, and an interrupted run starts again from the beginning (there is no
resume), so keep the tab open while a run is going and copy the results to Drive after every run.
