"""
Training script for latent world model on RoboMimic datasets.

Jointly trains:
- CNN encoder (image -> latent)
- CNN decoder (latent -> image)
- Latent dynamics (z, x, a -> Δz, Δx)
"""

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from wmhopper.datasets.robomimic_loader import RoboMimicDataset
from wmhopper.models.vision.encoder import CNNEncoder
from wmhopper.models.vision.decoder import CNNDecoder
from wmhopper.models.vision.latent_dynamics import LatentDynamics
from wmhopper.models.vision.ensemble_latent_dynamics import EnsembleLatentDynamics
from wmhopper.utils.seed import set_global_seed, get_device
from wmhopper.utils.logger import create_run_dir
from wmhopper.utils.plot import plot_training_curves

# Optional perceptual loss
try:
    from wmhopper.models.vision.perceptual_loss import CombinedReconstructionLoss
    HAS_PERCEPTUAL = True
except ImportError:
    HAS_PERCEPTUAL = False


class LatentWorldModel(nn.Module):
    """
    Full latent world model with encoder, decoder, and dynamics.
    
    Attributes:
        encoder: CNN encoder.
        decoder: CNN decoder.
        dynamics: Latent dynamics (single or ensemble).
    """
    
    def __init__(
        self,
        latent_dim: int = 64,
        lowdim_dim: int = 10,
        action_dim: int = 7,
        image_size: Tuple[int, int] = (84, 84),
        input_channels: int = 3,
        hidden_dim: int = 256,
        ensemble_size: int = 1,
    ):
        super().__init__()
        
        self.latent_dim = latent_dim
        self.lowdim_dim = lowdim_dim
        self.action_dim = action_dim
        self.image_size = image_size
        
        # Encoder
        self.encoder = CNNEncoder(
            latent_dim=latent_dim,
            input_channels=input_channels,
            input_size=image_size,
        )
        
        # Decoder
        self.decoder = CNNDecoder(
            latent_dim=latent_dim,
            output_channels=input_channels,
            output_size=image_size,
        )
        
        # Dynamics
        if ensemble_size > 1:
            self.dynamics = EnsembleLatentDynamics(
                ensemble_size=ensemble_size,
                latent_dim=latent_dim,
                lowdim_dim=lowdim_dim,
                action_dim=action_dim,
                hidden_dim=hidden_dim,
            )
            self.is_ensemble = True
        else:
            self.dynamics = LatentDynamics(
                latent_dim=latent_dim,
                lowdim_dim=lowdim_dim,
                action_dim=action_dim,
                hidden_dim=hidden_dim,
            )
            self.is_ensemble = False
    
    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """Encode images to latent."""
        return self.encoder(images)
    
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent to images."""
        return self.decoder(z)
    
    def forward(
        self,
        images: torch.Tensor,
        lowdim: torch.Tensor,
        actions: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass: encode, predict next, decode.
        
        Args:
            images: Current images (B, C, H, W) or (B, H, W, C).
            lowdim: Current low-dim obs (B, lowdim_dim).
            actions: Actions (B, action_dim).
        
        Returns:
            Dict with z_curr, z_next_pred, x_next_pred, img_recon, etc.
        """
        # Encode current image
        z_curr = self.encode(images)
        
        # Predict next state
        if self.is_ensemble:
            z_next, x_next = self.dynamics.predict_next(z_curr, lowdim, actions)
        else:
            z_next, x_next = self.dynamics.predict_next(z_curr, lowdim, actions)
        
        # Decode current latent for reconstruction
        img_recon = self.decode(z_curr)
        
        # Decode predicted next latent
        img_next_pred = self.decode(z_next)
        
        return {
            "z_curr": z_curr,
            "z_next_pred": z_next,
            "x_next_pred": x_next,
            "img_recon": img_recon,
            "img_next_pred": img_next_pred,
        }
    
    def save(self, path: Path) -> None:
        """Save model checkpoint."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        state = {
            "encoder": self.encoder.state_dict(),
            "decoder": self.decoder.state_dict(),
            "dynamics": self.dynamics.state_dict(),
            "config": {
                "latent_dim": self.latent_dim,
                "lowdim_dim": self.lowdim_dim,
                "action_dim": self.action_dim,
                "image_size": self.image_size,
                "is_ensemble": self.is_ensemble,
                "ensemble_size": self.dynamics.ensemble_size if self.is_ensemble else 1,
            },
        }
        torch.save(state, path)
        print(f"Saved model to {path}")
    
    @classmethod
    def load(cls, path: Path, device: torch.device) -> "LatentWorldModel":
        """Load model from checkpoint."""
        state = torch.load(path, map_location=device)
        config = state["config"]
        
        model = cls(
            latent_dim=config["latent_dim"],
            lowdim_dim=config["lowdim_dim"],
            action_dim=config["action_dim"],
            image_size=tuple(config["image_size"]),
            ensemble_size=config.get("ensemble_size", 1),
        ).to(device)
        
        model.encoder.load_state_dict(state["encoder"])
        model.decoder.load_state_dict(state["decoder"])
        model.dynamics.load_state_dict(state["dynamics"])
        
        return model


def prepare_dataset(
    dataset: RoboMimicDataset,
    device: torch.device,
    max_transitions: Optional[int] = None,
) -> Tuple[TensorDataset, TensorDataset]:
    """
    Load dataset and prepare train/val splits.
    
    Returns:
        Tuple of (train_dataset, val_dataset) as TensorDatasets.
    """
    print("Loading transitions...")
    
    # Collect all transitions
    all_images = []
    all_images_next = []
    all_lowdim = []
    all_lowdim_next = []
    all_actions = []
    
    count = 0
    for trans in tqdm(dataset.iter_transitions(include_images=True)):
        all_images.append(trans["image_obs"])
        all_images_next.append(trans["image_next"])
        all_lowdim.append(trans["lowdim_obs"])
        all_lowdim_next.append(trans["lowdim_next"])
        all_actions.append(trans["action"])
        
        count += 1
        if max_transitions and count >= max_transitions:
            break
    
    # Convert to tensors
    images = torch.tensor(np.stack(all_images), dtype=torch.float32)
    images_next = torch.tensor(np.stack(all_images_next), dtype=torch.float32)
    lowdim = torch.tensor(np.stack(all_lowdim), dtype=torch.float32)
    lowdim_next = torch.tensor(np.stack(all_lowdim_next), dtype=torch.float32)
    actions = torch.tensor(np.stack(all_actions), dtype=torch.float32)
    
    # Normalize low-dim and actions
    lowdim_mean = lowdim.mean(dim=0)
    lowdim_std = lowdim.std(dim=0) + 1e-8
    lowdim = (lowdim - lowdim_mean) / lowdim_std
    lowdim_next = (lowdim_next - lowdim_mean) / lowdim_std
    
    action_mean = actions.mean(dim=0)
    action_std = actions.std(dim=0) + 1e-8
    actions = (actions - action_mean) / action_std
    
    # Train/val split (90/10)
    n = len(images)
    n_train = int(0.9 * n)
    
    indices = torch.randperm(n)
    train_idx = indices[:n_train]
    val_idx = indices[n_train:]
    
    train_dataset = TensorDataset(
        images[train_idx],
        images_next[train_idx],
        lowdim[train_idx],
        lowdim_next[train_idx],
        actions[train_idx],
    )
    
    val_dataset = TensorDataset(
        images[val_idx],
        images_next[val_idx],
        lowdim[val_idx],
        lowdim_next[val_idx],
        actions[val_idx],
    )
    
    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")
    
    return train_dataset, val_dataset


def train_latent_world_model(
    hdf5_path: str,
    output_dir: str = "runs/latent_wm",
    image_key: str = "agentview_image",
    image_size: int = 84,
    latent_dim: int = 64,
    hidden_dim: int = 256,
    ensemble_size: int = 3,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    epochs: int = 50,
    alpha: float = 1.0,  # Weight for x dynamics loss
    beta: float = 1.0,   # Weight for reconstruction loss
    use_perceptual: bool = False,  # Use VGG perceptual loss
    perceptual_weight: float = 0.1,  # Weight for perceptual loss
    max_transitions: Optional[int] = None,
    seed: int = 42,
    tag: str = "robomimic",
) -> Path:
    """
    Train a latent world model on RoboMimic data.
    
    Args:
        hdf5_path: Path to RoboMimic HDF5 file.
        output_dir: Output directory.
        image_key: Key for image observations.
        image_size: Target image size.
        latent_dim: Latent dimension.
        hidden_dim: Hidden layer size.
        ensemble_size: Number of ensemble members.
        batch_size: Training batch size.
        learning_rate: Learning rate.
        epochs: Number of training epochs.
        alpha: Weight for low-dim dynamics loss.
        beta: Weight for reconstruction loss.
        max_transitions: Limit number of transitions.
        seed: Random seed.
        tag: Tag for run directory.
    
    Returns:
        Path to output directory.
    """
    set_global_seed(seed)
    device = get_device()
    
    # Create output directory
    run_dir = create_run_dir(output_dir, tag)
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("LATENT WORLD MODEL TRAINING")
    print("=" * 60)
    print(f"HDF5: {hdf5_path}")
    print(f"Output: {run_dir}")
    print(f"Device: {device}")
    
    # Load dataset
    dataset = RoboMimicDataset(
        hdf5_path=hdf5_path,
        image_key=image_key,
        image_size=(image_size, image_size),
    )
    
    train_dataset, val_dataset = prepare_dataset(
        dataset, device, max_transitions=max_transitions
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # Create model
    model = LatentWorldModel(
        latent_dim=latent_dim,
        lowdim_dim=dataset.lowdim_dim,
        action_dim=dataset.action_dim,
        image_size=(image_size, image_size),
        hidden_dim=hidden_dim,
        ensemble_size=ensemble_size,
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # Loss functions
    if use_perceptual and HAS_PERCEPTUAL:
        print("Using perceptual loss (VGG-based)")
        recon_loss_fn = CombinedReconstructionLoss(
            pixel_weight=1.0,
            perceptual_weight=perceptual_weight,
        ).to(device)
        use_perceptual_loss = True
    else:
        if use_perceptual and not HAS_PERCEPTUAL:
            print("Warning: Perceptual loss requested but not available, using MSE")
        recon_loss_fn = nn.MSELoss()
        use_perceptual_loss = False
    
    # Training metrics
    train_losses = []
    val_losses = []
    best_val_loss = float("inf")
    
    # Save config
    config = {
        "hdf5_path": str(hdf5_path),
        "image_key": image_key,
        "image_size": image_size,
        "latent_dim": latent_dim,
        "hidden_dim": hidden_dim,
        "ensemble_size": ensemble_size,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "epochs": epochs,
        "alpha": alpha,
        "beta": beta,
        "seed": seed,
        "device": str(device),
        "timestamp": datetime.now().isoformat(),
    }
    with open(run_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)
    
    # Training loop
    for epoch in range(epochs):
        model.train()
        epoch_losses = {"total": 0, "dynamics": 0, "recon": 0}
        
        for batch in train_loader:
            images, images_next, lowdim, lowdim_next, actions = [
                x.to(device) for x in batch
            ]
            
            # Handle HWC format - add contiguous() for MPS compatibility
            if images.dim() == 4 and images.shape[-1] == 3:
                images = images.permute(0, 3, 1, 2).contiguous()
                images_next = images_next.permute(0, 3, 1, 2).contiguous()
            
            optimizer.zero_grad()
            
            # Encode
            z_curr = model.encode(images)
            z_next = model.encode(images_next)
            
            # Dynamics loss
            if model.is_ensemble:
                dyn_loss = 0.0
                for i in range(ensemble_size):
                    loss_i, z_loss_i, x_loss_i = model.dynamics.compute_loss(
                        z_curr, lowdim, actions, z_next, lowdim_next, member_idx=i
                    )
                    dyn_loss = dyn_loss + loss_i
                dyn_loss = dyn_loss / ensemble_size
            else:
                dyn_loss, _, _ = model.dynamics.compute_loss(
                    z_curr, lowdim, actions, z_next, lowdim_next
                )
            
            # Reconstruction loss
            img_recon = model.decode(z_curr)
            if use_perceptual_loss:
                recon_loss, pixel_loss, perc_loss = recon_loss_fn(img_recon, images)
            else:
                recon_loss = recon_loss_fn(img_recon, images)
            
            # Total loss
            total_loss = dyn_loss + beta * recon_loss
            
            total_loss.backward()
            optimizer.step()
            
            epoch_losses["total"] += total_loss.item()
            epoch_losses["dynamics"] += dyn_loss.item()
            epoch_losses["recon"] += recon_loss.item()
        
        # Average losses
        n_batches = len(train_loader)
        for k in epoch_losses:
            epoch_losses[k] /= n_batches
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                images, images_next, lowdim, lowdim_next, actions = [
                    x.to(device) for x in batch
                ]
                
                if images.dim() == 4 and images.shape[-1] == 3:
                    images = images.permute(0, 3, 1, 2).contiguous()
                    images_next = images_next.permute(0, 3, 1, 2).contiguous()
                
                z_curr = model.encode(images)
                z_next = model.encode(images_next)
                
                if model.is_ensemble:
                    dyn_loss = 0.0
                    for i in range(ensemble_size):
                        loss_i, _, _ = model.dynamics.compute_loss(
                            z_curr, lowdim, actions, z_next, lowdim_next, member_idx=i
                        )
                        dyn_loss = dyn_loss + loss_i
                    dyn_loss = dyn_loss / ensemble_size
                else:
                    dyn_loss, _, _ = model.dynamics.compute_loss(
                        z_curr, lowdim, actions, z_next, lowdim_next
                    )
                
                img_recon = model.decode(z_curr)
                if use_perceptual_loss:
                    recon_loss, _, _ = recon_loss_fn(img_recon, images)
                else:
                    recon_loss = recon_loss_fn(img_recon, images)
                
                val_loss += (dyn_loss + beta * recon_loss).item()
        
        val_loss /= len(val_loader)
        
        train_losses.append(epoch_losses["total"])
        val_losses.append(val_loss)
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model.save(checkpoint_dir / "model_best.pt")
        
        print(f"Epoch {epoch+1}/{epochs}: "
              f"Train={epoch_losses['total']:.4f} "
              f"(dyn={epoch_losses['dynamics']:.4f}, rec={epoch_losses['recon']:.4f}) "
              f"Val={val_loss:.4f}")
    
    # Save final model
    model.save(checkpoint_dir / "model_final.pt")
    
    # Save training curves
    plots_dir = run_dir / "plots"
    plots_dir.mkdir(exist_ok=True)
    plot_training_curves(
        epochs=np.arange(1, len(train_losses) + 1),
        train_loss=np.array(train_losses),
        val_loss=np.array(val_losses),
        save_path=plots_dir / "training_curves.png",
        title="Latent World Model Training",
    )
    
    print(f"\nTraining complete!")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Outputs saved to: {run_dir}")
    
    return run_dir


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Train latent world model on RoboMimic data"
    )
    parser.add_argument(
        "--hdf5", type=str, required=True,
        help="Path to RoboMimic HDF5 file"
    )
    parser.add_argument(
        "--output_dir", type=str, default="runs",
        help="Output directory"
    )
    parser.add_argument(
        "--image_key", type=str, default="agentview_image",
        help="Key for image observations"
    )
    parser.add_argument(
        "--image_size", type=int, default=84,
        help="Target image size"
    )
    parser.add_argument(
        "--latent_dim", type=int, default=64,
        help="Latent space dimension"
    )
    parser.add_argument(
        "--hidden_dim", type=int, default=256,
        help="Hidden layer dimension"
    )
    parser.add_argument(
        "--ensemble_size", type=int, default=3,
        help="Number of dynamics ensemble members"
    )
    parser.add_argument(
        "--batch_size", type=int, default=64,
        help="Training batch size"
    )
    parser.add_argument(
        "--lr", type=float, default=1e-3,
        help="Learning rate"
    )
    parser.add_argument(
        "--epochs", type=int, default=50,
        help="Number of epochs"
    )
    parser.add_argument(
        "--alpha", type=float, default=1.0,
        help="Weight for low-dim dynamics loss"
    )
    parser.add_argument(
        "--beta", type=float, default=1.0,
        help="Weight for reconstruction loss"
    )
    parser.add_argument(
        "--perceptual", action="store_true",
        help="Use VGG perceptual loss for sharper reconstructions"
    )
    parser.add_argument(
        "--perceptual_weight", type=float, default=0.1,
        help="Weight for perceptual loss (default: 0.1)"
    )
    parser.add_argument(
        "--max_transitions", type=int, default=None,
        help="Limit number of transitions"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed"
    )
    parser.add_argument(
        "--tag", type=str, default="robomimic",
        help="Tag for run directory"
    )
    
    args = parser.parse_args()
    
    train_latent_world_model(
        hdf5_path=args.hdf5,
        output_dir=args.output_dir,
        image_key=args.image_key,
        image_size=args.image_size,
        latent_dim=args.latent_dim,
        hidden_dim=args.hidden_dim,
        ensemble_size=args.ensemble_size,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        epochs=args.epochs,
        alpha=args.alpha,
        beta=args.beta,
        use_perceptual=args.perceptual,
        perceptual_weight=args.perceptual_weight,
        max_transitions=args.max_transitions,
        seed=args.seed,
        tag=args.tag,
    )


if __name__ == "__main__":
    main()
