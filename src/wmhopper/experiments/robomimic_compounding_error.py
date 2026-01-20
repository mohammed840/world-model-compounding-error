"""
Compounding error experiment for RoboMimic latent world models.

Analyzes how prediction errors grow with horizon for:
- Low-dim observations (x)
- Latent representations (z)
- Reconstructed images (pixel MSE / PSNR)
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from tqdm import tqdm

from wmhopper.datasets.robomimic_loader import RoboMimicDataset
from wmhopper.training.train_latent_world_model import LatentWorldModel
from wmhopper.utils.seed import set_global_seed, get_device
from wmhopper.utils.logger import create_run_dir


def compute_psnr(img1: np.ndarray, img2: np.ndarray) -> float:
    """Compute Peak Signal-to-Noise Ratio.
    
    Args:
        img1: First image (H, W, C) or (B, H, W, C) in [0, 1].
        img2: Second image with same shape in [0, 1].
    
    Returns:
        PSNR value in dB.
    """
    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')
    return 20 * np.log10(1.0 / np.sqrt(mse))


def run_robomimic_compounding_error(
    model_path: str,
    hdf5_path: str,
    output_dir: str,
    horizons: List[int] = [1, 5, 10, 25, 50],
    num_segments: int = 50,
    image_key: str = "agentview_image",
    image_size: int = 84,
    seed: int = 42,
) -> Dict:
    """
    Run compounding error experiment on RoboMimic data.
    
    Args:
        model_path: Path to trained latent world model checkpoint.
        hdf5_path: Path to RoboMimic HDF5 file.
        output_dir: Output directory for results.
        horizons: List of horizon lengths to evaluate.
        num_segments: Number of trajectory segments to evaluate.
        image_key: Key for image observations.
        image_size: Image size.
        seed: Random seed.
    
    Returns:
        Results dictionary.
    """
    set_global_seed(seed)
    device = get_device()
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("ROBOMIMIC COMPOUNDING ERROR EXPERIMENT")
    print("=" * 60)
    
    # Load model
    print(f"Loading model from {model_path}")
    model = LatentWorldModel.load(model_path, device)
    model.eval()
    
    # Load dataset
    print(f"Loading dataset from {hdf5_path}")
    dataset = RoboMimicDataset(
        hdf5_path=hdf5_path,
        image_key=image_key,
        image_size=(image_size, image_size),
    )
    
    # Collect trajectory segments
    print(f"Collecting {num_segments} trajectory segments...")
    max_horizon = max(horizons)
    
    # Load demos that are long enough
    segments = []
    for demo_idx in range(min(dataset.num_demos, num_segments * 2)):
        demo = dataset.get_demo(demo_idx, include_images=True)
        T = len(demo["actions"])
        
        if T >= max_horizon + 1:
            # Random starting point
            start = np.random.randint(0, T - max_horizon)
            
            segments.append({
                "images": demo["images"][start:start + max_horizon + 1],
                "lowdim": demo["lowdim_obs"][start:start + max_horizon + 1],
                "actions": demo["actions"][start:start + max_horizon],
            })
            
            if len(segments) >= num_segments:
                break
    
    print(f"Collected {len(segments)} segments")
    
    # Normalize low-dim (same as training)
    all_lowdim = np.concatenate([s["lowdim"] for s in segments], axis=0)
    lowdim_mean = all_lowdim.mean(axis=0)
    lowdim_std = all_lowdim.std(axis=0) + 1e-8
    
    all_actions = np.concatenate([s["actions"] for s in segments], axis=0)
    action_mean = all_actions.mean(axis=0)
    action_std = all_actions.std(axis=0) + 1e-8
    
    # Results storage
    results = {h: {"z_mse": [], "x_mse": [], "img_mse": [], "psnr": [], "disagreement": []}
               for h in horizons}
    
    # Evaluate each segment
    print("Running open-loop rollouts...")
    for seg in tqdm(segments):
        images = torch.tensor(seg["images"], dtype=torch.float32).to(device)
        lowdim = torch.tensor(seg["lowdim"], dtype=torch.float32).to(device)
        actions = torch.tensor(seg["actions"], dtype=torch.float32).to(device)
        
        # Normalize
        lowdim = (lowdim - torch.tensor(lowdim_mean, device=device)) / torch.tensor(lowdim_std, device=device)
        actions = (actions - torch.tensor(action_mean, device=device)) / torch.tensor(action_std, device=device)
        
        # Handle HWC format
        if images.dim() == 4 and images.shape[-1] == 3:
            images_chw = images.permute(0, 3, 1, 2)
        else:
            images_chw = images
        
        with torch.no_grad():
            # Encode all ground truth images
            z_gt = model.encode(images_chw)
            
            # Start rollout from t=0
            z_curr = z_gt[0:1].clone()
            x_curr = lowdim[0:1].clone()
            
            for h in range(1, max_horizon + 1):
                action = actions[h-1:h]
                
                # Predict next state
                z_next, x_next = model.dynamics.predict_next(z_curr, x_curr, action)
                
                if h in horizons:
                    # Compute errors
                    z_mse = ((z_next - z_gt[h:h+1]) ** 2).mean().item()
                    x_mse = ((x_next - lowdim[h:h+1]) ** 2).mean().item()
                    
                    # Decode and compute image error
                    img_pred = model.decode(z_next)
                    img_gt = images_chw[h:h+1]
                    img_mse = ((img_pred - img_gt) ** 2).mean().item()
                    
                    # PSNR
                    img_pred_np = img_pred.cpu().numpy()[0].transpose(1, 2, 0)
                    img_gt_np = img_gt.cpu().numpy()[0].transpose(1, 2, 0)
                    psnr = compute_psnr(img_pred_np, img_gt_np)
                    
                    # Disagreement (if ensemble)
                    if model.is_ensemble:
                        z_d, x_d = model.dynamics.compute_disagreement(z_curr, x_curr, action)
                        disagreement = (z_d + x_d).item()
                    else:
                        disagreement = 0.0
                    
                    results[h]["z_mse"].append(z_mse)
                    results[h]["x_mse"].append(x_mse)
                    results[h]["img_mse"].append(img_mse)
                    results[h]["psnr"].append(psnr)
                    results[h]["disagreement"].append(disagreement)
                
                z_curr = z_next
                x_curr = x_next
    
    # Aggregate results
    summary = {}
    print("\nCompounding Error Results:")
    print("-" * 70)
    print(f"{'Horizon':>8} | {'Z MSE':>12} | {'X MSE':>12} | {'Img MSE':>12} | {'PSNR':>10} | {'Disagree':>10}")
    print("-" * 70)
    
    for h in horizons:
        z_mse_mean = np.mean(results[h]["z_mse"])
        z_mse_std = np.std(results[h]["z_mse"])
        x_mse_mean = np.mean(results[h]["x_mse"])
        x_mse_std = np.std(results[h]["x_mse"])
        img_mse_mean = np.mean(results[h]["img_mse"])
        psnr_mean = np.mean([p for p in results[h]["psnr"] if p != float('inf')])
        disagree_mean = np.mean(results[h]["disagreement"])
        
        summary[h] = {
            "z_mse_mean": z_mse_mean,
            "z_mse_std": z_mse_std,
            "x_mse_mean": x_mse_mean,
            "x_mse_std": x_mse_std,
            "img_mse_mean": img_mse_mean,
            "psnr_mean": psnr_mean,
            "disagreement_mean": disagree_mean,
        }
        
        print(f"{h:>8} | {z_mse_mean:>10.4f} ± {z_mse_std:.2f} | "
              f"{x_mse_mean:>10.4f} ± {x_mse_std:.2f} | "
              f"{img_mse_mean:>10.6f} | {psnr_mean:>8.2f} dB | {disagree_mean:>10.6f}")
    
    # Save results
    with open(output_dir / "compounding_error_results.json", "w") as f:
        json.dump(summary, f, indent=2)
    
    np.savez(
        output_dir / "compounding_error_data.npz",
        horizons=horizons,
        **{f"h{h}_{k}": np.array(v) for h in horizons for k, v in results[h].items()},
    )
    
    # Plot results
    try:
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Z MSE
        z_means = [summary[h]["z_mse_mean"] for h in horizons]
        z_stds = [summary[h]["z_mse_std"] for h in horizons]
        axes[0, 0].errorbar(horizons, z_means, yerr=z_stds, marker='o', capsize=3)
        axes[0, 0].set_xlabel("Horizon")
        axes[0, 0].set_ylabel("Latent MSE")
        axes[0, 0].set_title("Latent Space Error vs Horizon")
        axes[0, 0].grid(True, alpha=0.3)
        
        # X MSE
        x_means = [summary[h]["x_mse_mean"] for h in horizons]
        x_stds = [summary[h]["x_mse_std"] for h in horizons]
        axes[0, 1].errorbar(horizons, x_means, yerr=x_stds, marker='s', capsize=3)
        axes[0, 1].set_xlabel("Horizon")
        axes[0, 1].set_ylabel("Low-dim MSE")
        axes[0, 1].set_title("Low-dim Error vs Horizon")
        axes[0, 1].grid(True, alpha=0.3)
        
        # Image MSE
        img_means = [summary[h]["img_mse_mean"] for h in horizons]
        axes[1, 0].plot(horizons, img_means, marker='^')
        axes[1, 0].set_xlabel("Horizon")
        axes[1, 0].set_ylabel("Pixel MSE")
        axes[1, 0].set_title("Image Reconstruction Error vs Horizon")
        axes[1, 0].grid(True, alpha=0.3)
        
        # PSNR
        psnr_means = [summary[h]["psnr_mean"] for h in horizons]
        axes[1, 1].plot(horizons, psnr_means, marker='d', color='green')
        axes[1, 1].set_xlabel("Horizon")
        axes[1, 1].set_ylabel("PSNR (dB)")
        axes[1, 1].set_title("Image Quality (PSNR) vs Horizon")
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_dir / "compounding_error_robomimic.png", dpi=150)
        plt.close()
        print(f"\nSaved plot to {output_dir / 'compounding_error_robomimic.png'}")
        
    except ImportError:
        print("matplotlib not available, skipping plots")
    
    print(f"\nResults saved to {output_dir}")
    
    return summary


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Run compounding error experiment on RoboMimic"
    )
    parser.add_argument(
        "--model", type=str, required=True,
        help="Path to trained model checkpoint"
    )
    parser.add_argument(
        "--hdf5", type=str, required=True,
        help="Path to RoboMimic HDF5 file"
    )
    parser.add_argument(
        "--output_dir", type=str, default="runs/robomimic_compounding",
        help="Output directory"
    )
    parser.add_argument(
        "--horizons", type=int, nargs="+", default=[1, 5, 10, 25, 50],
        help="Horizons to evaluate"
    )
    parser.add_argument(
        "--num_segments", type=int, default=50,
        help="Number of trajectory segments"
    )
    parser.add_argument(
        "--image_key", type=str, default="agentview_image",
        help="Image observation key"
    )
    parser.add_argument(
        "--image_size", type=int, default=84,
        help="Image size"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed"
    )
    
    args = parser.parse_args()
    
    run_robomimic_compounding_error(
        model_path=args.model,
        hdf5_path=args.hdf5,
        output_dir=args.output_dir,
        horizons=args.horizons,
        num_segments=args.num_segments,
        image_key=args.image_key,
        image_size=args.image_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
