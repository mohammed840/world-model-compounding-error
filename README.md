# Compounding Error in Latent World Models for Robotic Manipulation

A research implementation investigating prediction error accumulation in learned world models for Model Predictive Control (MPC). This project demonstrates how compounding error fundamentally limits long-horizon planning in neural network-based dynamics models.

## Abstract

World models enable robots to plan by simulating future outcomes without physical interaction. However, prediction errors accumulate over extended horizons, degrading planning reliability. This research quantifies compounding error in latent world models trained on the RoboMimic manipulation benchmark, providing empirical evidence that error growth follows exponential patterns and establishing practical guidelines for error-aware planning.

## Key Findings

### Compounding Error Growth

We measured prediction error across increasing time horizons on the Square manipulation task:

| Horizon (Steps) | Low-dim MSE | Image MSE | PSNR (dB) | Error Growth |
|-----------------|-------------|-----------|-----------|--------------|
| 1 | 0.002 | 0.027 | 16.0 | Baseline |
| 5 | 0.015 | 0.028 | 15.8 | 7.5x |
| 10 | 0.031 | 0.031 | 15.5 | 15.5x |
| 25 | 0.095 | 0.040 | 14.5 | 47.5x |
| 50 | 0.318 | 0.061 | 12.9 | 159x |

### Training Performance

Model convergence over 50 epochs:

| Epoch | Train Loss | Validation Loss | Reconstruction Loss |
|-------|-----------|-----------------|---------------------|
| 1 | -1,783 | -2,498 | 2.76 |
| 10 | -2,591 | -2,592 | 2.61 |
| 50 | -2,615 | -2,602 | 2.60 |

### Experimental Outputs

All experimental results are available in the `runs/` directory:

- **Training Curves:** `runs/20260120_170302_square_task/plots/training_curves.png`
- **Compounding Error Analysis:** `runs/square_compounding/compounding_error_robomimic.png`
- **Video Predictions:** `runs/square_videos/*.gif`
- **Interactive Dashboard:** `runs/dashboard.html`

### Training Curves

![Training Curves](runs/20260120_170302_square_task/plots/training_curves.png)

*Model convergence over 50 epochs showing train and validation loss. The model converges smoothly with no overfitting.*

### Compounding Error Analysis

![Compounding Error](runs/square_compounding/compounding_error_robomimic.png)

*Prediction error across increasing horizons. Top-left: Latent space error. Top-right: Low-dimensional state error. Bottom-left: Image reconstruction error. Bottom-right: PSNR quality metric showing degradation from 16.0 dB to 12.9 dB.*

### Video Predictions (Ground Truth vs Model)

Side-by-side comparison of real robot data (left) and model predictions (right):

![Demo 1](runs/square_videos/prediction_demo15_start1.gif)

![Demo 2](runs/square_videos/prediction_demo30_start52.gif)

![Demo 3](runs/square_videos/prediction_demo95_start18.gif)

*Left: Ground truth from RoboMimic dataset. Right: World model predictions. Note how predictions become static over time—this is compounding error in action.*

---

## Background

### World Models in Robotics

World models are neural networks that learn environment dynamics from observational data. Given a current state and action, they predict subsequent states, enabling model-based planning without requiring physical environment interaction (Ha and Schmidhuber, 2018; Hafner et al., 2019).

### The Compounding Error Problem

When world models predict multiple steps into the future, each prediction introduces small errors. These errors propagate through subsequent predictions, causing exponential degradation in accuracy (Janner et al., 2019). This phenomenon fundamentally limits the planning horizon for model-based control.

### Latent World Models

Rather than predicting directly in observation space, latent world models compress observations into a compact latent representation, predict dynamics in this space, and decode back to observations (Watter et al., 2015; Hafner et al., 2019). This approach reduces computational cost but may amplify compounding error through the encoding-decoding process.

---

## Methodology

### Dataset

We utilize the RoboMimic benchmark (Mandlekar et al., 2021), specifically the Square task:

| Property | Value |
|----------|-------|
| Task | Square nut placement |
| Demonstrations | 200 (proficient human) |
| Total Transitions | 30,154 |
| Observation | 84x84 RGB images |
| Action Dimension | 7 (end-effector control) |

**Dataset Download:**

The dataset is not included in this repository due to size constraints. Download from RoboMimic:

```bash
# Install robomimic
pip install robomimic

# Download Square task with images
python -m robomimic.scripts.download_datasets \
  --download_dir datasets \
  --tasks square \
  --dataset_types ph \
  --hdf5_types image

# Alternative: Download from HuggingFace
# The datasets are also available at: https://huggingface.co/datasets/amandlek/robomimic
```

After download, your directory structure should be:
```
datasets/
└── square/
    └── ph/
        └── image_v15.hdf5    # 30,154 transitions with 84x84 images
```

**Citation for RoboMimic:**
```bibtex
@inproceedings{robomimic2021,
  title={What Matters in Learning from Offline Human Demonstrations for Robot Manipulation},
  author={Mandlekar, Ajay and Xu, Danfei and Wong, Josiah and others},
  booktitle={Conference on Robot Learning (CoRL)},
  year={2021}
}
```

### Model Architecture

**Encoder:** 4-layer convolutional neural network mapping 84x84x3 images to 256-dimensional latent vectors.

**Dynamics Model:** Ensemble of 3 multi-layer perceptrons, each predicting Gaussian distributions over next-state deltas. Ensemble disagreement provides uncertainty quantification.

**Decoder:** 4-layer transposed convolutional network reconstructing images from latent vectors.

**Loss Function:**
- Dynamics Loss: Negative log-likelihood under predicted Gaussian
- Reconstruction Loss: MSE + VGG perceptual loss (Simonyan and Zisserman, 2014)

### Training Configuration

| Parameter | Value |
|-----------|-------|
| Epochs | 50 |
| Batch Size | 32 |
| Learning Rate | 1e-3 |
| Latent Dimension | 256 |
| Ensemble Size | 3 |
| Perceptual Loss Weight | 0.1 |
| Device | Apple MPS |

### Evaluation Protocol

To measure compounding error:

1. Sample 50 trajectory segments from the validation set
2. Encode the initial observation to latent space
3. Roll out the dynamics model for H steps using recorded actions
4. Compare predicted states to ground truth at each horizon
5. Report MSE and PSNR metrics

---

## Results

### Quantitative Analysis

**Low-dimensional State Error:** Increases 159x from horizon 1 to horizon 50, demonstrating exponential error accumulation in the learned dynamics.

**Image Reconstruction Quality:** PSNR degrades from 16.0 dB to 12.9 dB (3.1 dB loss), indicating substantial visual quality degradation.

**Ensemble Disagreement:** Model uncertainty increases 3x over the prediction horizon, correlating with prediction error.

### Qualitative Analysis

Video predictions reveal that model outputs become increasingly static as the horizon extends. This phenomenon, termed "mode collapse to the mean," occurs when the model predicts safe average states rather than dynamic variations, a direct consequence of compounding error.

### Implications for MPC

These findings suggest practical guidelines for model-based planning:

1. **Horizon Limitation:** Restrict planning horizons to 10 steps or fewer for reliable predictions
2. **Frequent Re-planning:** Update plans with real observations to reset error accumulation
3. **Uncertainty Penalization:** Use ensemble disagreement to down-weight uncertain predictions

---

## Installation

### Requirements

- Python 3.9+
- PyTorch 2.0+
- macOS (Apple MPS) or Linux (CUDA optional)

### Setup

```bash
git clone <repository-url>
cd wm-hopper-error-aware-mpc

python -m venv venv
source venv/bin/activate

pip install -e ".[dev]"
```

---

## Reproduction

### Train Latent World Model

```bash
python -m wmhopper.training.train_latent_world_model \
  --hdf5 datasets/square/ph/image_v15.hdf5 \
  --image_key agentview_image \
  --latent_dim 256 \
  --epochs 50 \
  --perceptual \
  --tag square_task
```

### Run Compounding Error Experiment

```bash
python -m wmhopper.experiments.robomimic_compounding_error \
  --model runs/<run_dir>/checkpoints/model_best.pt \
  --hdf5 datasets/square/ph/image_v15.hdf5 \
  --horizons 1 5 10 25 50 \
  --output runs/compounding_error
```

### Generate Video Predictions

```bash
python -m wmhopper.experiments.robomimic_video_prediction \
  --model runs/<run_dir>/checkpoints/model_best.pt \
  --hdf5 datasets/square/ph/image_v15.hdf5 \
  --output_dir runs/videos \
  --num_videos 5
```

---

## Project Structure

```
wm-hopper-error-aware-mpc/
├── src/wmhopper/
│   ├── datasets/          # Data loaders (RoboMimic, replay buffers)
│   ├── models/            # Neural network architectures
│   │   └── vision/        # CNN encoder, decoder, perceptual loss
│   ├── training/          # Training scripts
│   └── experiments/       # Evaluation scripts
├── datasets/              # Downloaded RoboMimic data
├── runs/                  # Experimental outputs
└── tests/                 # Unit tests
```

---

## Limitations

1. **Architecture Simplicity:** The 4-layer CNN encoder has limited capacity for capturing fine visual details. Deeper architectures (ResNet) would improve reconstruction quality.

2. **Single Task Evaluation:** Results are specific to the Square manipulation task. Multi-task evaluation would strengthen generalizability claims.

3. **Deterministic Dynamics:** While the ensemble provides uncertainty estimation, the underlying dynamics are deterministic. Stochastic dynamics models may behave differently.

---

## References

Ha, D., & Schmidhuber, J. (2018). World Models. arXiv preprint arXiv:1803.10122.

Hafner, D., Lillicrap, T., Fischer, I., Villegas, R., Ha, D., Lee, H., & Davidson, J. (2019). Learning Latent Dynamics for Planning from Pixels. International Conference on Machine Learning (ICML).

Janner, M., Fu, J., Zhang, M., & Levine, S. (2019). When to Trust Your Model: Model-Based Policy Optimization. Advances in Neural Information Processing Systems (NeurIPS).

Mandlekar, A., Xu, D., Wong, J., Nasiriany, S., Wang, C., Kulkarni, R., ... & Martín-Martín, R. (2021). What Matters in Learning from Offline Human Demonstrations for Robot Manipulation. Conference on Robot Learning (CoRL).

Watter, M., Springenberg, J., Boedecker, J., & Riedmiller, M. (2015). Embed to Control: A Locally Linear Latent Dynamics Model for Control from Raw Images. Advances in Neural Information Processing Systems (NeurIPS).

Simonyan, K., & Zisserman, A. (2014). Very Deep Convolutional Networks for Large-Scale Image Recognition. arXiv preprint arXiv:1409.1556.

Chua, K., Calandra, R., McAllister, R., & Levine, S. (2018). Deep Reinforcement Learning in a Handful of Trials using Probabilistic Dynamics Models. Advances in Neural Information Processing Systems (NeurIPS).

---

## License

MIT License

## Acknowledgments

This research utilizes the RoboMimic benchmark developed by Stanford Vision and Learning Lab. We thank the authors for making their data and code publicly available.
