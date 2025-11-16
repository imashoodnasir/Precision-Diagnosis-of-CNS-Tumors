
# Domain-Adaptive MRI Learning Model (DA-MLM)

This repository provides a reference PyTorch implementation of the **Domain-Adaptive MRI Learning Model (DA-MLM)** for cross-domain CNS tumor diagnosis on BraTS 2020 and REMBRANDT MRI datasets.

The code follows the steps described in the paper:

1. Dataset acquisition and organization
2. MRI preprocessing pipeline
3. Mixed-domain mini-batch construction
4. Hybrid 3D CNN + Transformer encoder
5. Domain adaptation module (adversarial, contrastive, covariance)
6. Task heads for classification and segmentation
7. Loss functions and total objective
8. Training protocol
9. Evaluation (intra-domain and cross-domain)

> **Note:** This implementation is meant as a solid starting point and template.  
> Paths, dataset formats, and hyperparameters should be adapted to your local environment and GPU resources.

## Environment

- Python >= 3.9
- PyTorch >= 2.0
- nibabel (for NIfTI IO)
- numpy, scipy
- tqdm, pyyaml

Install dependencies, for example:

```bash
pip install torch torchvision torchaudio
pip install nibabel numpy scipy tqdm pyyaml
```

## Project Structure

```text
da_mlm_project/
  README.md
  config.yaml
  train.py
  datasets.py
  models.py
  losses.py
  utils.py
```

## Configuration

Hyperparameters and paths are specified in `config.yaml`.  
At minimum, update:

- `data.brats_root` – path to BraTS 2020 preprocessed data
- `data.rembrandt_root` – path to REMBRANDT preprocessed data
- `training.output_dir` – output directory for logs and checkpoints

## Preprocessing (Step 2)

This reference code assumes that MRI volumes have already been:

- converted to NIfTI,
- z-score normalized per sequence,
- bias-field corrected (e.g., N4ITK),
- skull stripped,
- resampled to an isotropic voxel size,
- and converted to 4-channel 3D volumes (T1, T1ce, T2, FLAIR).

Patch extraction is implemented on-the-fly in `MultiDomainPatchDataset` using a fixed patch size and stride.

If you already have pre-extracted patches, you can adapt `__getitem__` to directly load them from disk.

## Usage

### 1. Train DA-MLM

```bash
python train.py --config config.yaml
```

### 2. Evaluate only

Use the `--eval-only` flag and provide a checkpoint path:

```bash
python train.py --config config.yaml --eval-only --checkpoint path/to/checkpoint.pt
```

## Notes

- The implementation focuses on clarity of the research pipeline rather than maximum efficiency.
- Domain adaptation losses (adversarial, contrastive, covariance) are implemented in `losses.py` and used in `train.py`.
- The same code supports both BraTS-only, REMBRANDT-only, and mixed-domain training, controlled via the configuration file.

