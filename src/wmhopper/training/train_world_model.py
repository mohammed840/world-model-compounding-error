"""
World model training script.

Trains a probabilistic ensemble dynamics model using Gaussian NLL loss.
"""

import argparse
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from wmhopper.data.replay import ReplayBuffer, train_val_split
from wmhopper.models.dynamics_ensemble import DynamicsEnsemble
from wmhopper.models.reward_head import RewardHead
from wmhopper.utils.seed import set_global_seed, get_device
from wmhopper.utils.logger import Logger, save_config
from wmhopper.utils.plot import plot_training_curves


def create_dataset(
    data: Dict[str, np.ndarray],
    device: torch.device
) -> TensorDataset:
    """
    Create a PyTorch dataset from buffer data.
    
    Args:
        data: Dictionary with obs, actions, rewards, next_obs, dones.
        device: Device to place tensors on.
    
    Returns:
        TensorDataset for training.
    """
    obs = torch.from_numpy(data["obs"]).float()
    actions = torch.from_numpy(data["actions"]).float()
    rewards = torch.from_numpy(data["rewards"]).float()
    next_obs = torch.from_numpy(data["next_obs"]).float()
    
    # Compute delta observations (what we're predicting)
    delta_obs = next_obs - obs
    
    return TensorDataset(obs, actions, delta_obs, rewards, next_obs)


def train_epoch(
    ensemble: DynamicsEnsemble,
    reward_head: Optional[RewardHead],
    dataloader: DataLoader,
    optimizers: list,
    reward_optimizer: Optional[optim.Optimizer],
    device: torch.device,
    update_normalizer: bool = False
) -> Dict[str, float]:
    """
    Train for one epoch.
    
    Args:
        ensemble: Dynamics ensemble model.
        reward_head: Optional reward prediction head.
        dataloader: Training data loader.
        optimizers: List of optimizers (one per ensemble member).
        reward_optimizer: Optimizer for reward head.
        device: Training device.
        update_normalizer: Whether to update normalization stats.
    
    Returns:
        Dictionary of training metrics.
    """
    ensemble.train()
    if reward_head is not None:
        reward_head.train()
    
    total_dynamics_loss = 0.0
    total_reward_loss = 0.0
    num_batches = 0
    
    for batch in dataloader:
        obs, actions, delta_obs, rewards, next_obs = [x.to(device) for x in batch]
        
        # Update normalizer statistics (only during first epoch)
        if update_normalizer and ensemble.normalizer is not None:
            with torch.no_grad():
                ensemble.update_normalizer(obs, actions)
        
        # Train each ensemble member
        member_losses = []
        for i, optimizer in enumerate(optimizers):
            optimizer.zero_grad()
            loss = ensemble.gaussian_nll_loss(obs, actions, delta_obs, member_idx=i)
            loss.backward()
            optimizer.step()
            member_losses.append(loss.item())
        
        total_dynamics_loss += np.mean(member_losses)
        
        # Train reward head if provided
        if reward_head is not None and reward_optimizer is not None:
            reward_optimizer.zero_grad()
            reward_loss = reward_head.loss(obs, actions, next_obs, rewards)
            reward_loss.backward()
            reward_optimizer.step()
            total_reward_loss += reward_loss.item()
        
        num_batches += 1
    
    metrics = {
        "dynamics_loss": total_dynamics_loss / num_batches,
    }
    if reward_head is not None:
        metrics["reward_loss"] = total_reward_loss / num_batches
    
    return metrics


def validate(
    ensemble: DynamicsEnsemble,
    reward_head: Optional[RewardHead],
    dataloader: DataLoader,
    device: torch.device
) -> Dict[str, float]:
    """
    Validate the model.
    
    Args:
        ensemble: Dynamics ensemble model.
        reward_head: Optional reward head.
        dataloader: Validation data loader.
        device: Device.
    
    Returns:
        Dictionary of validation metrics.
    """
    ensemble.eval()
    if reward_head is not None:
        reward_head.eval()
    
    total_dynamics_loss = 0.0
    total_reward_loss = 0.0
    total_disagreement = 0.0
    num_batches = 0
    
    with torch.no_grad():
        for batch in dataloader:
            obs, actions, delta_obs, rewards, next_obs = [x.to(device) for x in batch]
            
            # Compute dynamics loss (average over ensemble)
            losses = [
                ensemble.gaussian_nll_loss(obs, actions, delta_obs, member_idx=i).item()
                for i in range(ensemble.ensemble_size)
            ]
            total_dynamics_loss += np.mean(losses)
            
            # Compute ensemble disagreement
            disagreement = ensemble.compute_disagreement(obs, actions)
            total_disagreement += disagreement.mean().item()
            
            # Compute reward loss
            if reward_head is not None:
                reward_loss = reward_head.loss(obs, actions, next_obs, rewards)
                total_reward_loss += reward_loss.item()
            
            num_batches += 1
    
    metrics = {
        "val_dynamics_loss": total_dynamics_loss / num_batches,
        "val_disagreement": total_disagreement / num_batches,
    }
    if reward_head is not None:
        metrics["val_reward_loss"] = total_reward_loss / num_batches
    
    return metrics


def train_world_model(
    buffer_path: str,
    output_dir: str,
    ensemble_size: int = 5,
    hidden_dims: list = [512, 512],
    batch_size: int = 512,
    learning_rate: float = 1e-3,
    epochs: int = 80,
    val_ratio: float = 0.1,
    train_reward_head: bool = True,
    seed: int = 42,
) -> Tuple[DynamicsEnsemble, Optional[RewardHead]]:
    """
    Train a world model ensemble.
    
    Args:
        buffer_path: Path to the replay buffer NPZ file.
        output_dir: Directory to save outputs.
        ensemble_size: Number of ensemble members.
        hidden_dims: Hidden layer dimensions.
        batch_size: Training batch size.
        learning_rate: Learning rate.
        epochs: Number of training epochs.
        val_ratio: Validation data ratio.
        train_reward_head: Whether to train a reward head.
        seed: Random seed.
    
    Returns:
        Tuple of (trained ensemble, optional reward head).
    """
    set_global_seed(seed)
    device = get_device()
    print(f"Training on device: {device}")
    
    # Setup logging
    output_dir = Path(output_dir)
    logger = Logger(output_dir, experiment_name="world_model_training")
    
    # Load data
    buffer = ReplayBuffer.load(buffer_path)
    train_data, val_data = train_val_split(buffer, val_ratio=val_ratio, seed=seed)
    
    print(f"Training samples: {len(train_data['obs'])}")
    print(f"Validation samples: {len(val_data['obs'])}")
    
    # Create datasets and dataloaders
    train_dataset = create_dataset(train_data, device)
    val_dataset = create_dataset(val_data, device)
    
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False
    )
    
    # Create models
    obs_dim = buffer.obs_dim
    act_dim = buffer.act_dim
    
    ensemble = DynamicsEnsemble(
        obs_dim=obs_dim,
        act_dim=act_dim,
        ensemble_size=ensemble_size,
        hidden_dims=hidden_dims,
        normalize_inputs=True,
    ).to(device)
    
    reward_head = None
    reward_optimizer = None
    if train_reward_head:
        reward_head = RewardHead(obs_dim=obs_dim, act_dim=act_dim).to(device)
        reward_optimizer = optim.Adam(reward_head.parameters(), lr=learning_rate)
    
    # Create optimizers (one per ensemble member for bootstrap training)
    optimizers = [
        optim.Adam(member.parameters(), lr=learning_rate)
        for member in ensemble.members
    ]
    
    # Save config
    config = {
        "buffer_path": str(buffer_path),
        "obs_dim": obs_dim,
        "act_dim": act_dim,
        "ensemble_size": ensemble_size,
        "hidden_dims": hidden_dims,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "epochs": epochs,
        "val_ratio": val_ratio,
        "train_reward_head": train_reward_head,
        "seed": seed,
        "device": str(device),
    }
    logger.log_config(config)
    
    # Training loop
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    
    for epoch in tqdm(range(epochs), desc="Training"):
        # Train
        train_metrics = train_epoch(
            ensemble, reward_head, train_loader, optimizers, reward_optimizer,
            device, update_normalizer=(epoch == 0)
        )
        
        # Validate
        val_metrics = validate(ensemble, reward_head, val_loader, device)
        
        # Log metrics
        metrics = {**train_metrics, **val_metrics, "epoch": epoch}
        logger.log(metrics)
        
        train_losses.append(train_metrics["dynamics_loss"])
        val_losses.append(val_metrics["val_dynamics_loss"])
        
        # Save best model
        if val_metrics["val_dynamics_loss"] < best_val_loss:
            best_val_loss = val_metrics["val_dynamics_loss"]
            ensemble.save(logger.get_checkpoint_path("ensemble_best.pt"))
            if reward_head is not None:
                torch.save(
                    reward_head.state_dict(),
                    logger.get_checkpoint_path("reward_head_best.pt")
                )
        
        # Progress print every 10 epochs
        if (epoch + 1) % 10 == 0:
            print(f"\nEpoch {epoch + 1}/{epochs}")
            print(f"  Train loss: {train_metrics['dynamics_loss']:.4f}")
            print(f"  Val loss: {val_metrics['val_dynamics_loss']:.4f}")
            print(f"  Val disagreement: {val_metrics['val_disagreement']:.4f}")
    
    # Save final model
    ensemble.save(logger.get_checkpoint_path("ensemble_final.pt"))
    if reward_head is not None:
        torch.save(
            reward_head.state_dict(),
            logger.get_checkpoint_path("reward_head_final.pt")
        )
    
    # Plot training curves
    plot_training_curves(
        epochs=np.arange(epochs),
        train_loss=np.array(train_losses),
        val_loss=np.array(val_losses),
        save_path=logger.get_plot_path("training_curves.png"),
        title="World Model Training"
    )
    
    print(f"\nTraining complete!")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Outputs saved to: {output_dir}")
    
    return ensemble, reward_head


def main():
    """CLI entry point for world model training."""
    parser = argparse.ArgumentParser(
        description="Train probabilistic ensemble world model"
    )
    parser.add_argument(
        "--data", type=str, required=True,
        help="Path to replay buffer NPZ file"
    )
    parser.add_argument(
        "--output", type=str, default="runs/world_model",
        help="Output directory"
    )
    parser.add_argument(
        "--ensemble_size", type=int, default=5,
        help="Number of ensemble members"
    )
    parser.add_argument(
        "--hidden_dims", type=int, nargs="+", default=[512, 512],
        help="Hidden layer dimensions"
    )
    parser.add_argument(
        "--batch_size", type=int, default=512,
        help="Training batch size"
    )
    parser.add_argument(
        "--lr", type=float, default=1e-3,
        help="Learning rate"
    )
    parser.add_argument(
        "--epochs", type=int, default=80,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--val_ratio", type=float, default=0.1,
        help="Validation data ratio"
    )
    parser.add_argument(
        "--no_reward_head", action="store_true",
        help="Disable reward head training"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed"
    )
    
    args = parser.parse_args()
    
    train_world_model(
        buffer_path=args.data,
        output_dir=args.output,
        ensemble_size=args.ensemble_size,
        hidden_dims=args.hidden_dims,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        epochs=args.epochs,
        val_ratio=args.val_ratio,
        train_reward_head=not args.no_reward_head,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
