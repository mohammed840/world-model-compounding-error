"""
Generate video predictions comparing model rollouts vs ground truth.

Creates side-by-side animations showing predicted vs actual frames.
"""

import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from tqdm import tqdm

from wmhopper.datasets.robomimic_loader import RoboMimicDataset
from wmhopper.training.train_latent_world_model import LatentWorldModel
from wmhopper.utils.seed import set_global_seed, get_device

# Check for video libraries
try:
    import imageio
    HAS_IMAGEIO = True
except ImportError:
    HAS_IMAGEIO = False


def generate_prediction_video(
    model: LatentWorldModel,
    dataset: RoboMimicDataset,
    demo_idx: int,
    start_step: int,
    num_steps: int,
    device: torch.device,
    output_path: Path,
    fps: int = 10,
) -> None:
    """Generate a side-by-side video of predicted vs actual frames."""
    
    # Get demo data
    demo = dataset.get_demo(demo_idx, include_images=True)
    
    images = demo["images"]  # (T, H, W, C)
    lowdim = demo["lowdim_obs"]  # (T, lowdim_dim)
    actions = demo["actions"]  # (T, action_dim)
    
    # Ensure we don't go past the demo length
    max_start = len(images) - num_steps - 1
    if start_step > max_start:
        start_step = max(0, max_start)
    
    end_step = start_step + num_steps
    
    # Convert to tensors
    img_seq = torch.tensor(images[start_step:end_step], dtype=torch.float32).to(device)
    lowdim_seq = torch.tensor(lowdim[start_step:end_step], dtype=torch.float32).to(device)
    action_seq = torch.tensor(actions[start_step:end_step], dtype=torch.float32).to(device)
    
    # Normalize low-dim (approximate)
    lowdim_mean = lowdim_seq.mean(dim=0)
    lowdim_std = lowdim_seq.std(dim=0) + 1e-8
    lowdim_seq_norm = (lowdim_seq - lowdim_mean) / lowdim_std
    
    # Normalize actions
    action_mean = action_seq.mean(dim=0)
    action_std = action_seq.std(dim=0) + 1e-8
    action_seq_norm = (action_seq - action_mean) / action_std
    
    # Handle image format
    if img_seq.shape[-1] == 3:  # HWC
        img_seq_chw = img_seq.permute(0, 3, 1, 2).contiguous()
    else:
        img_seq_chw = img_seq
    
    # Normalize images to [0, 1]
    if img_seq_chw.max() > 1.0:
        img_seq_chw = img_seq_chw / 255.0
    
    # Generate predictions
    model.eval()
    frames = []
    
    with torch.no_grad():
        # Initial encoding
        z_curr = model.encode(img_seq_chw[0:1])
        x_curr = lowdim_seq_norm[0:1]
        
        for t in range(num_steps - 1):
            # Get ground truth frame
            gt_frame = img_seq_chw[t].cpu().numpy().transpose(1, 2, 0)
            gt_frame = (gt_frame * 255).clip(0, 255).astype(np.uint8)
            
            # Decode current latent to get predicted frame
            pred_img = model.decode(z_curr)
            pred_frame = pred_img[0].cpu().numpy().transpose(1, 2, 0)
            pred_frame = (pred_frame * 255).clip(0, 255).astype(np.uint8)
            
            # Create side-by-side frame
            # Add labels
            h, w = gt_frame.shape[:2]
            combined = np.zeros((h + 20, w * 2 + 10, 3), dtype=np.uint8)
            combined[20:20+h, 0:w] = gt_frame
            combined[20:20+h, w+10:w*2+10] = pred_frame
            
            # Add text (simple approach - just white bar at top)
            combined[0:20, 0:w] = 50  # Dark gray for "Ground Truth"
            combined[0:20, w+10:w*2+10] = 80  # Slightly lighter for "Predicted"
            
            frames.append(combined)
            
            # Predict next state
            action = action_seq_norm[t:t+1]
            z_next, x_next = model.dynamics.predict_next(z_curr, x_curr, action)
            z_curr = z_next
            x_curr = x_next
    
    # Save video
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Save as GIF
    gif_path = output_path.with_suffix('.gif')
    imageio.mimsave(str(gif_path), frames, fps=fps, loop=0)
    print(f"Saved GIF to {gif_path}")
    
    # Save as MP4
    mp4_path = output_path.with_suffix('.mp4')
    imageio.mimsave(str(mp4_path), frames, fps=fps)
    print(f"Saved MP4 to {mp4_path}")


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Generate video predictions from RoboMimic data"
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
        "--output_dir", type=str, default="runs/robomimic_videos",
        help="Output directory"
    )
    parser.add_argument(
        "--num_videos", type=int, default=5,
        help="Number of videos to generate"
    )
    parser.add_argument(
        "--num_steps", type=int, default=30,
        help="Number of prediction steps per video"
    )
    parser.add_argument(
        "--fps", type=int, default=10,
        help="Frames per second"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed"
    )
    
    args = parser.parse_args()
    
    if not HAS_IMAGEIO:
        print("Error: imageio is required. Install with: pip install imageio imageio-ffmpeg")
        return
    
    set_global_seed(args.seed)
    device = get_device()
    
    print("=" * 60)
    print("ROBOMIMIC VIDEO PREDICTION")
    print("=" * 60)
    
    # Load model
    print(f"Loading model from {args.model}")
    model = LatentWorldModel.load(args.model, device)
    model.eval()
    
    # Load dataset
    print(f"Loading dataset from {args.hdf5}")
    dataset = RoboMimicDataset(
        hdf5_path=args.hdf5,
        image_key="agentview_image",
        image_size=(84, 84),
    )
    
    # Generate videos
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    np.random.seed(args.seed)
    demo_indices = np.random.choice(dataset.num_demos, size=args.num_videos, replace=False)
    
    print(f"\nGenerating {args.num_videos} videos...")
    for i, demo_idx in enumerate(tqdm(demo_indices)):
        # Random start point
        demo = dataset.get_demo(demo_idx, include_images=True)
        max_start = len(demo["images"]) - args.num_steps - 1
        start_step = np.random.randint(0, max(1, max_start))
        
        output_path = output_dir / f"prediction_demo{demo_idx}_start{start_step}"
        
        generate_prediction_video(
            model=model,
            dataset=dataset,
            demo_idx=demo_idx,
            start_step=start_step,
            num_steps=args.num_steps,
            device=device,
            output_path=output_path,
            fps=args.fps,
        )
    
    print(f"\nGenerated {args.num_videos} videos in {output_dir}")


if __name__ == "__main__":
    main()
