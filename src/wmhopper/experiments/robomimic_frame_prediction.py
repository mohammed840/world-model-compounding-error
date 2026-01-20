"""
Frame prediction visualization for RoboMimic latent world models.

Generates "true vs predicted" frame grids showing:
- Ground truth frames at t, t+1, t+5, t+10
- Predicted frames at same horizons
"""

import argparse
import json
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from tqdm import tqdm

from wmhopper.datasets.robomimic_loader import RoboMimicDataset
from wmhopper.training.train_latent_world_model import LatentWorldModel
from wmhopper.utils.seed import set_global_seed, get_device


def create_frame_grid(
    gt_frames: List[np.ndarray],
    pred_frames: List[np.ndarray],
    horizons: List[int],
) -> np.ndarray:
    """
    Create a grid of ground truth vs predicted frames.
    
    Args:
        gt_frames: List of ground truth frames (H, W, C).
        pred_frames: List of predicted frames (H, W, C).
        horizons: List of horizon labels.
    
    Returns:
        Grid image as numpy array.
    """
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        # Fallback: simple concatenation
        top_row = np.concatenate(gt_frames, axis=1)
        bottom_row = np.concatenate(pred_frames, axis=1)
        return np.concatenate([top_row, bottom_row], axis=0)
    
    h, w, c = gt_frames[0].shape
    n_cols = len(horizons)
    
    # Add padding and labels
    padding = 5
    label_height = 20
    
    grid_h = 2 * h + 3 * padding + 2 * label_height
    grid_w = n_cols * w + (n_cols + 1) * padding
    
    grid = np.ones((grid_h, grid_w, 3), dtype=np.uint8) * 255
    
    # Place images
    for i, (gt, pred, horizon) in enumerate(zip(gt_frames, pred_frames, horizons)):
        x = padding + i * (w + padding)
        
        # Ground truth (top row)
        y_gt = padding + label_height
        gt_uint8 = (gt * 255).astype(np.uint8) if gt.max() <= 1.0 else gt.astype(np.uint8)
        grid[y_gt:y_gt + h, x:x + w] = gt_uint8
        
        # Predicted (bottom row)
        y_pred = y_gt + h + padding + label_height
        pred_uint8 = (pred * 255).astype(np.uint8) if pred.max() <= 1.0 else pred.astype(np.uint8)
        grid[y_pred:y_pred + h, x:x + w] = pred_uint8
    
    # Add labels
    img = Image.fromarray(grid)
    draw = ImageDraw.Draw(img)
    
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 12)
    except (OSError, IOError):
        font = ImageFont.load_default()
    
    for i, horizon in enumerate(horizons):
        x = padding + i * (w + padding) + w // 2
        
        # Column label
        label = f"t+{horizon}" if horizon > 0 else "t"
        draw.text((x - 10, 2), label, fill=(0, 0, 0), font=font)
    
    # Row labels
    draw.text((2, padding + label_height + h // 2 - 6), "GT", fill=(0, 0, 0), font=font)
    draw.text((2, padding + label_height + h + padding + label_height + h // 2 - 6), 
              "Pred", fill=(0, 0, 0), font=font)
    
    return np.array(img)


def generate_frame_predictions(
    model_path: str,
    hdf5_path: str,
    output_dir: str,
    horizons: List[int] = [0, 1, 5, 10],
    num_examples: int = 10,
    image_key: str = "agentview_image",
    image_size: int = 84,
    seed: int = 42,
) -> Path:
    """
    Generate frame prediction visualizations.
    
    Args:
        model_path: Path to trained model checkpoint.
        hdf5_path: Path to RoboMimic HDF5 file.
        output_dir: Output directory.
        horizons: Horizons to visualize.
        num_examples: Number of example grids to generate.
        image_key: Image observation key.
        image_size: Image size.
        seed: Random seed.
    
    Returns:
        Path to output directory.
    """
    set_global_seed(seed)
    device = get_device()
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("ROBOMIMIC FRAME PREDICTION")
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
    
    max_horizon = max(horizons)
    
    # Normalize (approximate from a few demos)
    sample_demo = dataset.get_demo(0, include_images=True)
    lowdim_mean = sample_demo["lowdim_obs"].mean(axis=0)
    lowdim_std = sample_demo["lowdim_obs"].std(axis=0) + 1e-8
    action_mean = sample_demo["actions"].mean(axis=0)
    action_std = sample_demo["actions"].std(axis=0) + 1e-8
    
    # Generate examples
    grids = []
    metadata = []
    
    demo_indices = np.random.choice(
        min(dataset.num_demos, num_examples * 2), 
        size=min(num_examples, dataset.num_demos),
        replace=False
    )
    
    print(f"Generating {len(demo_indices)} frame grids...")
    
    for idx, demo_idx in enumerate(tqdm(demo_indices)):
        demo = dataset.get_demo(demo_idx, include_images=True)
        T = len(demo["actions"])
        
        if T < max_horizon + 1:
            continue
        
        # Random starting point
        start = np.random.randint(0, max(1, T - max_horizon - 1))
        
        images = demo["images"][start:start + max_horizon + 1]
        lowdim = demo["lowdim_obs"][start:start + max_horizon + 1]
        actions = demo["actions"][start:start + max_horizon]
        
        # To tensors
        images_t = torch.tensor(images, dtype=torch.float32).to(device)
        lowdim_t = torch.tensor(lowdim, dtype=torch.float32).to(device)
        actions_t = torch.tensor(actions, dtype=torch.float32).to(device)
        
        # Normalize
        lowdim_t = (lowdim_t - torch.tensor(lowdim_mean, device=device)) / torch.tensor(lowdim_std, device=device)
        actions_t = (actions_t - torch.tensor(action_mean, device=device)) / torch.tensor(action_std, device=device)
        
        # Handle HWC
        if images_t.dim() == 4 and images_t.shape[-1] == 3:
            images_chw = images_t.permute(0, 3, 1, 2)
        else:
            images_chw = images_t
        
        with torch.no_grad():
            # Encode initial state
            z_curr = model.encode(images_chw[0:1])
            x_curr = lowdim_t[0:1]
            
            gt_frames = []
            pred_frames = []
            
            for h in horizons:
                # Ground truth
                gt_img = images[h]
                if gt_img.max() > 1.0:
                    gt_img = gt_img / 255.0
                gt_frames.append(gt_img)
                
                if h == 0:
                    # For h=0, prediction = reconstruction
                    pred_img = model.decode(z_curr)
                    pred_img = pred_img.cpu().numpy()[0].transpose(1, 2, 0)
                else:
                    pred_img = model.decode(z_curr)
                    pred_img = pred_img.cpu().numpy()[0].transpose(1, 2, 0)
                
                pred_frames.append(pred_img)
            
            # Roll forward for predictions at each horizon
            z_curr = model.encode(images_chw[0:1])
            x_curr = lowdim_t[0:1]
            
            pred_at_h = {0: model.decode(z_curr).cpu().numpy()[0].transpose(1, 2, 0)}
            
            for step in range(1, max_horizon + 1):
                action = actions_t[step-1:step]
                z_curr, x_curr = model.dynamics.predict_next(z_curr, x_curr, action)
                
                if step in horizons:
                    pred_img = model.decode(z_curr).cpu().numpy()[0].transpose(1, 2, 0)
                    pred_at_h[step] = pred_img
            
            # Build final lists
            gt_frames = []
            pred_frames = []
            for h in horizons:
                gt_img = images[h]
                if gt_img.max() > 1.0:
                    gt_img = gt_img / 255.0
                gt_frames.append(gt_img)
                pred_frames.append(pred_at_h[h])
        
        # Create grid
        grid = create_frame_grid(gt_frames, pred_frames, horizons)
        grids.append(grid)
        
        # Save individual grid
        grid_path = output_dir / f"framegrid_demo{demo_idx}_start{start}.png"
        try:
            from PIL import Image
            Image.fromarray(grid).save(grid_path)
        except ImportError:
            import matplotlib.pyplot as plt
            plt.imsave(str(grid_path), grid)
        
        metadata.append({
            "demo_idx": int(demo_idx),
            "start_step": int(start),
            "horizons": horizons,
            "path": str(grid_path.name),
        })
    
    # Save metadata
    with open(output_dir / "frame_predictions_metadata.json", "w") as f:
        json.dump({
            "model_path": str(model_path),
            "hdf5_path": str(hdf5_path),
            "horizons": horizons,
            "examples": metadata,
        }, f, indent=2)
    
    print(f"\nGenerated {len(grids)} frame grids")
    print(f"Saved to {output_dir}")
    
    return output_dir


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Generate frame prediction visualizations for RoboMimic"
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
        "--output_dir", type=str, default="runs/robomimic_frames",
        help="Output directory"
    )
    parser.add_argument(
        "--horizons", type=int, nargs="+", default=[0, 1, 5, 10],
        help="Horizons to visualize"
    )
    parser.add_argument(
        "--num_examples", type=int, default=10,
        help="Number of examples to generate"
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
    
    generate_frame_predictions(
        model_path=args.model,
        hdf5_path=args.hdf5,
        output_dir=args.output_dir,
        horizons=args.horizons,
        num_examples=args.num_examples,
        image_key=args.image_key,
        image_size=args.image_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
