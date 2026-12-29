# DLR-DETR

Training-time geometric, photometric, and distribution-consistency framework (**D4 + LMA + RA-FDT**) built on DEIM (`D-FINE-S`) for single-class European pear rust lesion detection in UAV imagery.

All three components operate exclusively during training and add **zero parameters and zero latency** at inference.

## Components

| Component | Module | Description |
| :--- | :--- | :--- |
| **D4** | `engine/data/transforms/random_d4.py`, `engine/deim/d4_group.py` | Exact dihedral-group ($D_4$) image/box augmentation and inverse edge permutation for 8 square symmetries |
| **LMA** | `engine/data/transforms/linear_manifold_aug.py` | Linear-manifold augmentation perturbing luminance, opponent-color coordinates, and sharpness during training |
| **RA-FDT** | `engine/deim/rafdt_loss.py`, `engine/solver/rafdt_step.py` | Rotation-aware fine-grained distribution transport enforcing paired-view 1D $W_1$ consistency on FDR edge distributions |

## Directory Layout

```text
configs/
  base/                 # Shared DEIM / D-FINE / optimizer / dataloader configs
  deim_dfine/           # Detector architecture configs (10.30M params, 35.05 GFLOPs)
  dlr_detr/             # Training configs across cross_altitude (ca), grouped_std (gs), and cross_batch (cb)
engine/                 # Backbone, encoder, decoder, transforms, losses, and training solver
tests/                  # Unit tests for D4 transforms and RA-FDT loss
tools/                  # Evaluation, diagnostics, and paired-view screening scripts
train.py                # Main training entry point
```

## Quick Start

### 1. Run Unit Tests

```bash
python -m unittest tests.test_random_d4 tests.test_rafdt -v
```

### 2. Configure Dataset Paths

Update `img_folder` and `ann_file` in `configs/dlr_detr/*.yml` (or override them via `-u`) to point to your local COCO-format GYMNSA dataset.

### 3. Train

Baseline (`D4 + LMA`):

```bash
python train.py -c configs/dlr_detr/D01_d4_lma_ca_s0_22.yml -t <pretrained_coco.pth> --seed 0 --use-amp
```

Full `DLR-DETR` (`D4 + LMA + RA-FDT`):

```bash
RAFDT_MODE=d03_rafdt_w1 RAFDT_WEIGHT=0.25 RAFDT_BOX_WEIGHT=0.0 RAFDT_TEACHER=quality RAFDT_SYMMETRIC=0 \
  python train.py -c configs/dlr_detr/D01_d4_lma_ca_s0_22.yml -t <pretrained_coco.pth> --seed 0 --use-amp
```

### 4. Evaluate D4 Equivariance Error

```bash
python tools/eval_d4_equivariance_error.py --help
```

## Available Configs (`configs/dlr_detr/`)

For each split (`ca` = `cross_altitude`, `gs` = `grouped_std`, `cb` = `cross_batch`):

- `B00_noLMA_{ca,gs,cb}_s0_22.yml` — baseline detector
- `D01_vflip_{ca,gs,cb}_s0_22.yml` — vertical-flip ablation
- `D01_d4aug_{ca,gs,cb}_s0_22.yml` — D4 augmentation
- `D01_d4_lma_{ca,gs,cb}_s0_22.yml` — D4 + LMA (enable `RAFDT_MODE=d03_rafdt_w1` for full DLR-DETR)
