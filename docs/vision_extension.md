# Vision + Real-World Extension

This document explains the vision-based latent world model extension for the wm-hopper-error-aware-mpc repository.

## Overview

The core repository implements error-aware planning with state-based world models for Hopper-v4. This extension adds:

1. **Video/GIF recording** for qualitative evaluation
2. **RoboMimic dataset support** for real-world robotics data
3. **Latent world models** that operate on images + low-dimensional observations

## Why Images Matter

State-based world models (like our Hopper ensemble) have access to the full physical state:
- Joint positions and velocities
- Center of mass position
- Contact forces (implicit)

In real robotics, we often only have:
- Camera images (RGB)
- Proprioceptive sensors (joint encoders, IMU)
- End-effector position estimates

Learning dynamics directly in pixel space is challenging due to:
- High dimensionality (84×84×3 = 21,168 dimensions)
- Irrelevant variations (lighting, shadows)
- Compounding reconstruction errors

## Latent World Model Architecture

We use a hybrid approach: learn a compressed latent space for images while preserving low-dimensional observations.

### Encoder

Maps image $I_t$ to latent representation $z_t$:

$$z_t = e_\phi(I_t)$$

Architecture: 4-layer CNN with BatchNorm and ReLU.

| Layer | Output Shape | Kernel | Stride |
|-------|--------------|--------|--------|
| Conv1 | 32×41×41 | 4×4 | 2 |
| Conv2 | 64×20×20 | 4×4 | 2 |
| Conv3 | 128×9×9 | 4×4 | 2 |
| Conv4 | 256×4×4 | 4×4 | 2 |
| FC | 64 | - | - |

### Decoder

Maps latent $z_t$ back to image:

$$\hat{I}_t = d_\psi(z_t)$$

Architecture: Transposed CNN (mirror of encoder).

### Latent Dynamics

Predicts Gaussian distributions over state changes:

$$\Delta z \sim \mathcal{N}(\mu_z, \sigma_z^2), \quad \Delta x \sim \mathcal{N}(\mu_x, \sigma_x^2)$$

Given:
- Current latent: $z_t$
- Current low-dim: $x_t$
- Action: $a_t$

The next state is:

$$z_{t+1} = z_t + \Delta z, \quad x_{t+1} = x_t + \Delta x$$

### Training Objective

The total loss combines dynamics and reconstruction:

$$\mathcal{L} = \mathcal{L}_z + \alpha \mathcal{L}_x + \beta \mathcal{L}_{rec}$$

Where:

- $\mathcal{L}_z$: Gaussian NLL for latent dynamics
- $\mathcal{L}_x$: Gaussian NLL for low-dim dynamics
- $\mathcal{L}_{rec} = \|I_t - d_\psi(e_\phi(I_t))\|^2$: Reconstruction loss

### Uncertainty Estimation

We use an ensemble of latent dynamics models (default: 3 members).

Epistemic uncertainty is measured as disagreement:

$$\text{Disagreement} = \frac{1}{E} \sum_{e=1}^{E} \|\hat{z}_{t+1}^{(e)} - \bar{z}_{t+1}\|^2$$

## Differences from Hopper

| Aspect | Hopper (State-based) | RoboMimic (Vision) |
|--------|---------------------|-------------------|
| Observation | 11-dim state vector | 84×84 RGB image + low-dim |
| Dynamics space | State space | Latent space (64-dim) |
| Uncertainty | Ensemble on states | Ensemble on latents |
| Reconstruction | N/A | Required for visualization |
| Compounding | Linear in state error | Quadratic in pixel MSE |

## Usage

### Train Latent World Model

```bash
python -m wmhopper.training.train_latent_world_model \
    --hdf5 /path/to/robomimic.hdf5 \
    --image_key agentview_image \
    --image_size 84 \
    --latent_dim 64 \
    --ensemble_size 3 \
    --epochs 50
```

### Evaluate Compounding Error

```bash
python -m wmhopper.experiments.robomimic_compounding_error \
    --model runs/robomimic/checkpoints/model_best.pt \
    --hdf5 /path/to/robomimic.hdf5 \
    --horizons 1 5 10 25 50
```

### Generate Frame Predictions

```bash
python -m wmhopper.experiments.robomimic_frame_prediction \
    --model runs/robomimic/checkpoints/model_best.pt \
    --hdf5 /path/to/robomimic.hdf5 \
    --horizons 0 1 5 10 \
    --num_examples 10
```

## Limitations

1. **Pixel prediction blur**: Reconstructed images become blurry at long horizons
2. **Contact discontinuities**: Sharp state changes (contacts, collisions) are hard to predict
3. **Limited ensemble size**: Laptop training constrains ensemble to 3 members
4. **No reward prediction**: RoboMimic doesn't always have reward labels

## Future Directions

1. **Contrastive learning**: Replace reconstruction with contrastive objectives
2. **Transformer dynamics**: Use attention for temporal modeling
3. **Multi-view fusion**: Combine multiple camera views
4. **Sim-to-real transfer**: Pre-train on simulation, fine-tune on real data
