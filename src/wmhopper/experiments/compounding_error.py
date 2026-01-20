"""
Compounding error experiment.

Analyzes how prediction error accumulates over horizon in the learned world model
by comparing teacher-forced rollouts against ground truth trajectories.
"""

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from tqdm import tqdm

from wmhopper.data.replay import ReplayBuffer
from wmhopper.models.dynamics_ensemble import DynamicsEnsemble
from wmhopper.utils.seed import set_global_seed, get_device
from wmhopper.utils.logger import Logger, save_config
from wmhopper.utils.plot import plot_compounding_error, plot_calibration


def extract_trajectory_segments(
    buffer: ReplayBuffer,
    horizon: int,
    num_segments: int,
    seed: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract contiguous trajectory segments from the buffer.
    
    Args:
        buffer: Replay buffer with stored transitions.
        horizon: Length of each segment.
        num_segments: Number of segments to extract.
        seed: Random seed for reproducibility.
    
    Returns:
        Tuple of (obs, actions, next_obs), each of shape (num_segments, horizon, dim).
    """
    rng = np.random.default_rng(seed)
    
    data = buffer.get_all_data()
    total_len = len(data["obs"])
    
    segments_obs = []
    segments_actions = []
    segments_next_obs = []
    
    # Find valid start indices (avoiding episode boundaries)
    valid_starts = []
    for i in range(total_len - horizon):
        # Check that no episode ends within this segment
        if not data["dones"][i:i+horizon].any():
            valid_starts.append(i)
    
    if len(valid_starts) < num_segments:
        print(f"Warning: Only {len(valid_starts)} valid segments available, requested {num_segments}")
        num_segments = len(valid_starts)
    
    selected_starts = rng.choice(valid_starts, size=num_segments, replace=False)
    
    for start in selected_starts:
        end = start + horizon
        segments_obs.append(data["obs"][start:end])
        segments_actions.append(data["actions"][start:end])
        segments_next_obs.append(data["next_obs"][start:end])
    
    return (
        np.array(segments_obs),
        np.array(segments_actions),
        np.array(segments_next_obs)
    )


def run_compounding_error_experiment(
    ensemble: DynamicsEnsemble,
    buffer: ReplayBuffer,
    horizons: List[int] = [1, 5, 10, 25, 50],
    num_segments: int = 100,
    output_dir: Optional[str] = None,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """
    Run compounding error experiment.
    
    For each horizon H:
    1. Extract trajectory segments of length H from the buffer
    2. Roll out world model open-loop with teacher-forced actions
    3. Compute MSE between predictions and ground truth at each step
    
    Args:
        ensemble: Trained dynamics ensemble.
        buffer: Replay buffer with ground truth trajectories.
        horizons: List of horizons to evaluate.
        num_segments: Number of trajectory segments to use.
        output_dir: Optional directory to save results.
        seed: Random seed.
    
    Returns:
        Dictionary with:
        - horizons: array of horizon values
        - mse_mean/std: MSE statistics at each horizon
        - disagreement_mean/std: Disagreement statistics
        - per_step_mse: Full per-step MSE data (num_horizons, max_horizon)
    """
    set_global_seed(seed)
    device = get_device()
    ensemble = ensemble.to(device)
    ensemble.eval()
    
    max_horizon = max(horizons)
    
    # Extract segments at maximum horizon
    obs_segments, action_segments, next_obs_segments = extract_trajectory_segments(
        buffer, max_horizon, num_segments, seed
    )
    
    # Convert to tensors
    obs_tensor = torch.from_numpy(obs_segments).float().to(device)
    action_tensor = torch.from_numpy(action_segments).float().to(device)
    next_obs_tensor = torch.from_numpy(next_obs_segments).float().to(device)
    
    # Run open-loop rollouts
    print("Running open-loop world model rollouts...")
    
    # Compute full rollout to max horizon
    batch_size = obs_tensor.shape[0]
    obs_dim = obs_tensor.shape[2]
    
    predicted_obs = torch.zeros(batch_size, max_horizon, obs_dim, device=device)
    disagreements = torch.zeros(batch_size, max_horizon, device=device)
    
    current_obs = obs_tensor[:, 0]  # Start from true initial state
    
    with torch.no_grad():
        for t in tqdm(range(max_horizon), desc="Rolling out"):
            actions = action_tensor[:, t]
            
            # Compute disagreement
            disagreements[:, t] = ensemble.compute_disagreement(current_obs, actions)
            
            # Predict next state (using mean for consistent error measurement)
            next_obs = ensemble.predict_next_obs(
                current_obs, actions, deterministic=True
            )
            predicted_obs[:, t] = next_obs
            current_obs = next_obs
    
    # Compute error against ground truth
    true_next_obs = next_obs_tensor  # (batch, horizon, obs_dim)
    mse_per_step = ((predicted_obs - true_next_obs) ** 2).mean(dim=-1)  # (batch, horizon)
    mse_per_step = mse_per_step.cpu().numpy()
    disagreements = disagreements.cpu().numpy()
    
    # Aggregate results for each target horizon
    results = {
        "horizons": np.array(horizons),
        "mse_mean": np.zeros(len(horizons)),
        "mse_std": np.zeros(len(horizons)),
        "disagreement_mean": np.zeros(len(horizons)),
        "disagreement_std": np.zeros(len(horizons)),
        "per_step_mse": mse_per_step,
        "per_step_disagreement": disagreements,
    }
    
    for i, h in enumerate(horizons):
        # MSE at final step of this horizon
        mse_at_h = mse_per_step[:, h-1]  # h-1 because 0-indexed
        results["mse_mean"][i] = mse_at_h.mean()
        results["mse_std"][i] = mse_at_h.std()
        
        # Disagreement at final step
        dis_at_h = disagreements[:, h-1]
        results["disagreement_mean"][i] = dis_at_h.mean()
        results["disagreement_std"][i] = dis_at_h.std()
    
    print("\nCompounding Error Results:")
    print("-" * 50)
    for i, h in enumerate(horizons):
        print(f"Horizon {h:2d}: MSE = {results['mse_mean'][i]:.4f} ± {results['mse_std'][i]:.4f}, "
              f"Disagreement = {results['disagreement_mean'][i]:.4f}")
    
    # Save results and plots
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save raw data
        np.savez(
            output_dir / "compounding_error_data.npz",
            **results
        )
        
        # Generate plots
        plot_compounding_error(
            horizons=horizons,
            mse_mean=results["mse_mean"],
            mse_std=results["mse_std"],
            disagreement_mean=results["disagreement_mean"],
            disagreement_std=results["disagreement_std"],
            save_path=output_dir / "compounding_error.png",
        )
        
        # Calibration plot: predicted uncertainty vs realized error
        # Flatten and sample for visualization
        flat_disagreement = disagreements.flatten()
        flat_mse = mse_per_step.flatten()
        
        plot_calibration(
            predicted_uncertainty=flat_disagreement,
            realized_error=flat_mse,
            n_bins=10,
            save_path=output_dir / "uncertainty_calibration.png",
        )
        
        print(f"\nSaved results to {output_dir}")
    
    return results


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Run compounding error experiment"
    )
    parser.add_argument(
        "--model", type=str, required=True,
        help="Path to trained ensemble checkpoint"
    )
    parser.add_argument(
        "--data", type=str, required=True,
        help="Path to replay buffer"
    )
    parser.add_argument(
        "--horizons", type=int, nargs="+", default=[1, 5, 10, 25, 50],
        help="Horizons to evaluate"
    )
    parser.add_argument(
        "--num_segments", type=int, default=100,
        help="Number of trajectory segments"
    )
    parser.add_argument(
        "--output", type=str, default="runs/compounding_error",
        help="Output directory"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed"
    )
    
    args = parser.parse_args()
    
    # Load model and data
    device = get_device()
    ensemble = DynamicsEnsemble.load(args.model, device)
    buffer = ReplayBuffer.load(args.data)
    
    # Save config
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_config(vars(args), output_dir / "config.json")
    
    # Run experiment
    run_compounding_error_experiment(
        ensemble=ensemble,
        buffer=buffer,
        horizons=args.horizons,
        num_segments=args.num_segments,
        output_dir=args.output,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
