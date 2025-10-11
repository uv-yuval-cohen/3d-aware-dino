# Enhancing Vision Foundation Models for 3D Understanding

This repository contains the code for the research project "Enhancing Vision Foundation Models for 3D Understanding via Plücker Ray Integration & Parameter-Efficient Fine-Tuning". The project demonstrates a parameter-efficient method for imbuing a pre-trained DINOv2 Vision Transformer with 3D geometric awareness using Plücker coordinates.

## Project Structure

The project is divided into three main scripts, each corresponding to a phase of the research:

- `phase1_implementation.py`: Validates the 2D self-supervised fine-tuning pipeline using LoRA on the STL-10 dataset.
- `phase2_implementation.py`: Implements the 3D-aware model and conducts ablation studies on a single scene ("Lego") from the NeRF Synthetic dataset.
- `phase3_multiScene.py`: Scales the training to all 8 scenes of the NeRF Synthetic dataset to evaluate generalization.

## Setup

### 1. Prerequisites

- Python 3.8+
- PyTorch 2.0+
- A CUDA-enabled GPU is highly recommended for training. The scripts also support Apple's MPS for development.

### 2. Installation

Clone the repository and install the required dependencies:

```bash
git clone https://github.com/uv-yuval-cohen/3d-aware-dino.git
cd 3d-aware-dino
pip install -r requirements.txt
```

### 3. Data Setup

The project uses two datasets. The scripts are configured to look for them in specific directories.

**STL-10 Dataset (Phase 1)**

This dataset will be downloaded automatically by `phase1_implementation.py` into the `phase1_data/datasets/` directory upon first run. No manual action is needed.

**NeRF Synthetic Dataset (Phase 2 & 3)**

1. Download the NeRF Synthetic Blender dataset. A common source is the original NeRF author's page: [NeRF Data](https://www.matthewtancik.com/nerf)
2. Unzip the dataset.
3. Place the contents into the appropriate data directory. The expected path structure is:
   ```
   phase3_data/
   └── datasets/
       └── nerf_synthetic/
           ├── chair/
           ├── drums/
           ├── ficus/
           ├── hotdog/
           ├── lego/
           ├── materials/
           ├── mic/
           └── ship/
   ```
   *Note: For Phase 2, which only uses the 'lego' scene, the script expects the same structure but will only access the `lego` subfolder. For simplicity, it's recommended to use the `phase3_data` structure for all experiments.*

## Reproducing Results

You can reproduce the key experiments from the report by running the scripts as described below. All training logs, checkpoints, and plots will be saved to directories corresponding to the phase (e.g., `phase1_logs/`, `phase2_checkpoints/`).

### Phase 1: 2D Validation

To run the foundational 2D self-supervised training on the STL-10 dataset:

```bash
python phase1_implementation.py
```

### Phase 2: Single-Scene Ablation Study

These experiments run on the "lego" scene for 50 epochs.

**1. Final Model (Rays + Attention)**

This is the default configuration of the script.

```bash
python phase2_implementation.py
```

**2. "No-3D" Control (Zero Rays)**

To reproduce this, a minor modification is needed in `phase2_implementation.py` to disable the geometric information. In the `NeRFDataset`'s `load_view` helper function, modify the Plücker ray computation to return zeros.

```python
# In phase2_implementation.py -> NeRFDataset -> load_view()
# plucker_rays = compute_plucker_ray(item['camera_pose'])
plucker_rays = np.zeros(6, dtype=np.float32) # MODIFICATION
```

Then, run the script as normal.

### Phase 3: Multi-Scene Generalization

These experiments run on all 8 NeRF scenes for 50 epochs.

**1. Final Multi-Scene Model (Rays + Attention)**

Run the `phase3_multiScene.py` script, ensuring the `--scenes` flag is set to `all`.

```bash
python phase3_multiScene.py --scenes all
```

**2. Multi-Scene Baseline (Zero Rays)**

Similar to the Phase 2 control, a code modification is required in `phase3_multiScene.py` to provide zero-vectors instead of Plücker coordinates.

```python
# In phase3_multiScene.py -> NeRFDataset -> load_view()
# plucker_rays = compute_plucker_ray(item['camera_pose'])
plucker_rays = np.zeros(6, dtype=np.float32) # MODIFICATION
```

Then, run the script with the same command as the final model.

### Quick Test Mode

All scripts include a `--quick-test` flag. This is useful for quickly verifying that the pipeline works without a powerful GPU. It reduces the number of epochs, data augmentations, and steps per epoch for a fast run.

```bash
# Example for Phase 3
python phase3_multiScene.py --scenes lego --quick-test
```