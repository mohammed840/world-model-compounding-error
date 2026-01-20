"""
Master experiment runner.

Orchestrates the full experimental pipeline:
1. Data collection (or reuse cached)
2. World model training
3. Compounding error experiment
4. Uncertainty penalty sweep
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from wmhopper.data.collect import collect_mixed_data
from wmhopper.data.replay import ReplayBuffer
from wmhopper.training.train_world_model import train_world_model
from wmhopper.experiments.compounding_error import run_compounding_error_experiment
from wmhopper.experiments.penalty_sweep import run_penalty_sweep
from wmhopper.models.dynamics_ensemble import DynamicsEnsemble
from wmhopper.models.reward_head import RewardHead
from wmhopper.utils.seed import set_global_seed, get_device
from wmhopper.utils.logger import Logger, save_config, create_run_dir


def run_all(
    env_name: str = "Hopper-v4",
    tag: str = "baseline",
    base_dir: str = "runs",
    # Data collection
    num_transitions: int = 100_000,
    random_ratio: float = 0.3,
    sac_train_steps: int = 50000,
    reuse_data: Optional[str] = None,
    # World model training
    ensemble_size: int = 5,
    hidden_dims: list = [512, 512],
    batch_size: int = 512,
    learning_rate: float = 1e-3,
    epochs: int = 80,
    reuse_model: Optional[str] = None,
    # Compounding error
    horizons: list = [1, 5, 10, 25, 50],
    num_segments: int = 100,
    # Penalty sweep
    lambdas: list = [0.0, 0.05, 0.1, 0.2, 0.4],
    num_episodes: int = 10,
    max_steps: int = 1000,
    cem_horizon: int = 20,
    cem_samples: int = 512,
    cem_elites: int = 64,
    cem_iterations: int = 5,
    gamma: float = 0.99,
    # General
    seed: int = 42,
    skip_data: bool = False,
    skip_training: bool = False,
    skip_compounding: bool = False,
    skip_sweep: bool = False,
) -> Path:
    """
    Run the complete experimental pipeline.
    
    Args:
        env_name: Gymnasium environment.
        tag: Experiment tag for run directory.
        base_dir: Base directory for outputs.
        num_transitions: Total transitions to collect.
        random_ratio: Fraction from random policy.
        sac_train_steps: SAC training steps.
        reuse_data: Path to reuse existing data.
        ensemble_size: Number of ensemble members.
        hidden_dims: MLP hidden dimensions.
        batch_size: Training batch size.
        learning_rate: Learning rate.
        epochs: Training epochs.
        reuse_model: Path to reuse existing model.
        horizons: Horizons for compounding error.
        num_segments: Trajectory segments for analysis.
        lambdas: Lambda values for sweep.
        num_episodes: Episodes per lambda.
        max_steps: Max steps per episode.
        cem_horizon: CEM planning horizon.
        cem_samples: CEM samples.
        cem_elites: CEM elites.
        cem_iterations: CEM iterations.
        gamma: Discount factor.
        seed: Random seed.
        skip_*: Flags to skip stages.
    
    Returns:
        Path to the run directory.
    """
    set_global_seed(seed)
    device = get_device()
    
    # Create run directory
    run_dir = create_run_dir(base_dir, tag)
    logger = Logger(run_dir, experiment_name=f"run_all_{tag}")
    
    print("=" * 70)
    print("WORLD MODELS FOR LONG-HORIZON CONTROL WITH ERROR-AWARE PLANNING")
    print("=" * 70)
    print(f"Run directory: {run_dir}")
    print(f"Device: {device}")
    print(f"Seed: {seed}")
    print()
    
    # Save full configuration
    config = {
        "env_name": env_name,
        "tag": tag,
        "num_transitions": num_transitions,
        "random_ratio": random_ratio,
        "sac_train_steps": sac_train_steps,
        "ensemble_size": ensemble_size,
        "hidden_dims": hidden_dims,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "epochs": epochs,
        "horizons": horizons,
        "num_segments": num_segments,
        "lambdas": lambdas,
        "num_episodes": num_episodes,
        "max_steps": max_steps,
        "cem_horizon": cem_horizon,
        "cem_samples": cem_samples,
        "cem_elites": cem_elites,
        "cem_iterations": cem_iterations,
        "gamma": gamma,
        "seed": seed,
        "device": str(device),
        "timestamp": datetime.now().isoformat(),
    }
    logger.log_config(config)
    
    # Stage 1: Data Collection
    print("\n" + "=" * 70)
    print("STAGE 1: DATA COLLECTION")
    print("=" * 70)
    
    if reuse_data:
        data_path = Path(reuse_data)
        print(f"Reusing existing data from: {data_path}")
    elif skip_data:
        print("Skipping data collection (skip_data=True)")
        data_path = None
    else:
        data_dir = run_dir / "data"
        data_path = data_dir / "buffer.npz"
        
        buffer = collect_mixed_data(
            env_name=env_name,
            total_transitions=num_transitions,
            random_ratio=random_ratio,
            output_path=str(data_path),
            sac_train_steps=sac_train_steps,
            seed=seed,
        )
        print(f"Collected {len(buffer)} transitions")
    
    # Stage 2: World Model Training
    print("\n" + "=" * 70)
    print("STAGE 2: WORLD MODEL TRAINING")
    print("=" * 70)
    
    if reuse_model:
        model_path = Path(reuse_model)
        print(f"Reusing existing model from: {model_path}")
        ensemble = DynamicsEnsemble.load(model_path, device)
        
        # Try to load reward head
        reward_head_path = model_path.parent / "reward_head_best.pt"
        if reward_head_path.exists():
            reward_head = RewardHead(ensemble.obs_dim, ensemble.act_dim).to(device)
            reward_head.load_state_dict(torch.load(reward_head_path, map_location=device))
        else:
            reward_head = None
    elif skip_training:
        print("Skipping training (skip_training=True)")
        ensemble = None
        reward_head = None
    else:
        model_dir = run_dir / "model"
        
        ensemble, reward_head = train_world_model(
            buffer_path=str(data_path),
            output_dir=str(model_dir),
            ensemble_size=ensemble_size,
            hidden_dims=hidden_dims,
            batch_size=batch_size,
            learning_rate=learning_rate,
            epochs=epochs,
            train_reward_head=True,
            seed=seed,
        )
        
        model_path = model_dir / "checkpoints" / "ensemble_best.pt"
    
    # Stage 3: Compounding Error Experiment
    print("\n" + "=" * 70)
    print("STAGE 3: COMPOUNDING ERROR EXPERIMENT")
    print("=" * 70)
    
    if skip_compounding or ensemble is None:
        print("Skipping compounding error experiment")
    else:
        buffer = ReplayBuffer.load(data_path)
        
        compounding_dir = run_dir / "compounding_error"
        run_compounding_error_experiment(
            ensemble=ensemble,
            buffer=buffer,
            horizons=horizons,
            num_segments=num_segments,
            output_dir=str(compounding_dir),
            seed=seed,
        )
    
    # Stage 4: Penalty Sweep
    print("\n" + "=" * 70)
    print("STAGE 4: UNCERTAINTY PENALTY SWEEP")
    print("=" * 70)
    
    if skip_sweep or ensemble is None:
        print("Skipping penalty sweep")
        sweep_results = None
    else:
        sweep_dir = run_dir / "penalty_sweep"
        
        sweep_results = run_penalty_sweep(
            ensemble=ensemble,
            reward_head=reward_head,
            env_name=env_name,
            lambdas=lambdas,
            num_episodes=num_episodes,
            max_steps=max_steps,
            horizon=cem_horizon,
            samples=cem_samples,
            elites=cem_elites,
            iterations=cem_iterations,
            gamma=gamma,
            seed=seed,
            output_dir=str(sweep_dir),
        )
    
    # Final Summary
    print("\n" + "=" * 70)
    print("EXPERIMENT COMPLETE")
    print("=" * 70)
    print(f"\nOutputs saved to: {run_dir}")
    print("\nGenerated files:")
    for item in sorted(run_dir.rglob("*")):
        if item.is_file():
            rel_path = item.relative_to(run_dir)
            print(f"  {rel_path}")
    
    if sweep_results:
        print(f"\nBest λ: {sweep_results['best_lambda']}")
        print(f"Best return: {sweep_results['best_return']:.2f}")
    
    return run_dir


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Run complete world model experiment pipeline"
    )
    
    # Environment
    parser.add_argument("--env", type=str, default="Hopper-v4")
    parser.add_argument("--tag", type=str, default="baseline")
    parser.add_argument("--base_dir", type=str, default="runs")
    
    # Data collection
    parser.add_argument("--num_transitions", type=int, default=100_000)
    parser.add_argument("--random_ratio", type=float, default=0.3)
    parser.add_argument("--sac_train_steps", type=int, default=50000)
    parser.add_argument("--reuse_data", type=str, default=None)
    
    # Training
    parser.add_argument("--ensemble_size", type=int, default=5)
    parser.add_argument("--hidden_dims", type=int, nargs="+", default=[512, 512])
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--reuse_model", type=str, default=None)
    
    # Compounding error
    parser.add_argument("--horizons", type=int, nargs="+", default=[1, 5, 10, 25, 50])
    parser.add_argument("--num_segments", type=int, default=100)
    
    # Penalty sweep
    parser.add_argument("--lambdas", type=float, nargs="+", default=[0.0, 0.05, 0.1, 0.2, 0.4])
    parser.add_argument("--num_episodes", type=int, default=10)
    parser.add_argument("--max_steps", type=int, default=1000)
    parser.add_argument("--cem_horizon", type=int, default=20)
    parser.add_argument("--cem_samples", type=int, default=512)
    parser.add_argument("--cem_elites", type=int, default=64)
    parser.add_argument("--cem_iterations", type=int, default=5)
    parser.add_argument("--gamma", type=float, default=0.99)
    
    # General
    parser.add_argument("--seed", type=int, default=42)
    
    # Skip flags
    parser.add_argument("--skip_data", action="store_true")
    parser.add_argument("--skip_training", action="store_true")
    parser.add_argument("--skip_compounding", action="store_true")
    parser.add_argument("--skip_sweep", action="store_true")

    
    args = parser.parse_args()
    
    run_all(
        env_name=args.env,
        tag=args.tag,
        base_dir=args.base_dir,
        num_transitions=args.num_transitions,
        random_ratio=args.random_ratio,
        sac_train_steps=args.sac_train_steps,
        reuse_data=args.reuse_data,
        ensemble_size=args.ensemble_size,
        hidden_dims=args.hidden_dims,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        epochs=args.epochs,
        reuse_model=args.reuse_model,
        horizons=args.horizons,
        num_segments=args.num_segments,
        lambdas=args.lambdas,
        num_episodes=args.num_episodes,
        max_steps=args.max_steps,
        cem_horizon=args.cem_horizon,
        cem_samples=args.cem_samples,
        cem_elites=args.cem_elites,
        cem_iterations=args.cem_iterations,
        gamma=args.gamma,
        seed=args.seed,
        skip_data=args.skip_data,
        skip_training=args.skip_training,
        skip_compounding=args.skip_compounding,
        skip_sweep=args.skip_sweep,

    )


if __name__ == "__main__":
    main()
