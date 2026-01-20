"""
CLI for recording Hopper-v4 evaluation videos.

Records MP4 and GIF files for different controllers:
- Random policy
- MPC with λ=0 (baseline)
- MPC with λ=best (from sweep)
"""

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from wmhopper.envs.make_env import make_hopper_env, get_env_dims
from wmhopper.media.record import (
    record_episode,
    FrameOverlay,
    create_random_controller,
    create_mpc_controller,
)
from wmhopper.models.dynamics_ensemble import DynamicsEnsemble
from wmhopper.models.reward_head import RewardHead
from wmhopper.planning.cem_mpc import CEMMPC, CEMConfig
from wmhopper.utils.seed import set_global_seed, get_device


def find_best_lambda(run_dir: Path) -> float:
    """Find best lambda from penalty sweep results."""
    sweep_path = run_dir / "penalty_sweep" / "sweep_results.json"
    if sweep_path.exists():
        with open(sweep_path) as f:
            results = json.load(f)
        return results.get("best_lambda", 0.1)
    return 0.1  # Default


def record_hopper_videos(
    run_dir: str,
    env_name: str = "Hopper-v4",
    seeds: list = [0, 1, 2],
    max_steps: int = 1000,
    record_random: bool = True,
    record_mpc_zero: bool = True,
    record_mpc_best: bool = True,
    show_overlay: bool = True,
) -> Path:
    """
    Record evaluation videos for Hopper-v4.
    
    Args:
        run_dir: Path to run directory containing model checkpoints.
        env_name: Gymnasium environment name.
        seeds: List of seeds to record.
        max_steps: Maximum steps per episode.
        record_random: Record random policy episodes.
        record_mpc_zero: Record MPC λ=0 episodes.
        record_mpc_best: Record MPC λ=best episodes.
        show_overlay: Show step/return overlay on frames.
    
    Returns:
        Path to media output directory.
    """
    run_dir = Path(run_dir)
    media_dir = run_dir / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    
    device = get_device()
    
    # Load model
    model_path = run_dir / "model" / "checkpoints" / "ensemble_best.pt"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    print(f"Loading model from {model_path}")
    ensemble = DynamicsEnsemble.load(model_path, device)
    
    # Try to load reward head
    reward_head_path = run_dir / "model" / "checkpoints" / "reward_head_best.pt"
    reward_head = None
    if reward_head_path.exists():
        obs_dim, act_dim = get_env_dims(env_name)
        reward_head = RewardHead(obs_dim=obs_dim, act_dim=act_dim).to(device)
        reward_head.load_state_dict(torch.load(reward_head_path, map_location=device))
    
    # Find best lambda
    best_lambda = find_best_lambda(run_dir)
    print(f"Best λ from sweep: {best_lambda}")
    
    # Configure overlay
    overlay = FrameOverlay(
        show_step=True,
        show_return=True,
        show_predicted_return=False,
        show_uncertainty=False,
        show_lambda=True,
    ) if show_overlay else None
    
    # Track recorded files
    recorded_files = []
    
    for seed in seeds:
        set_global_seed(seed)
        print(f"\n=== Recording seed {seed} ===")
        
        # Create environment
        env = make_hopper_env(seed=seed, render_mode="rgb_array")
        obs_dim, act_dim = get_env_dims(env_name)
        
        # Record random controller
        if record_random:
            print(f"Recording random controller (seed={seed})...")
            controller = create_random_controller(
                action_dim=act_dim,
                action_low=env.action_space.low,
                action_high=env.action_space.high,
            )
            
            out_mp4 = media_dir / f"random_seed{seed}.mp4"
            out_gif = media_dir / f"random_seed{seed}.gif"
            
            # Temporarily disable lambda display for random
            if overlay:
                overlay.show_lambda = False
            
            result = record_episode(
                env=env,
                controller=controller,
                out_mp4=out_mp4,
                out_gif=out_gif,
                max_steps=max_steps,
                overlay=overlay,
            )
            
            if overlay:
                overlay.show_lambda = True
            
            recorded_files.extend([str(out_mp4), str(out_gif)])
            print(f"  Return: {result['return']:.2f}, Length: {result['length']}")
        
        # Create MPC planner
        config = CEMConfig(
            horizon=20,
            samples=512,
            elites=64,
            iterations=5,
            gamma=0.99,
            action_low=env.action_space.low,
            action_high=env.action_space.high,
            lambda_uncertainty=0.0,
        )
        
        # Record MPC λ=0
        if record_mpc_zero:
            print(f"Recording MPC λ=0 (seed={seed})...")
            
            config_zero = CEMConfig(
                horizon=20,
                samples=512,
                elites=64,
                iterations=5,
                gamma=0.99,
                action_low=env.action_space.low,
                action_high=env.action_space.high,
                lambda_uncertainty=0.0,
            )
            
            planner = CEMMPC(
                ensemble=ensemble,
                reward_head=reward_head,
                config=config_zero,
            )
            
            controller = create_mpc_controller(planner, lambda_uncertainty=0.0)
            
            out_mp4 = media_dir / f"mpc_lambda0.00_seed{seed}.mp4"
            out_gif = media_dir / f"mpc_lambda0.00_seed{seed}.gif"
            
            env.reset(seed=seed)
            result = record_episode(
                env=env,
                controller=controller,
                out_mp4=out_mp4,
                out_gif=out_gif,
                max_steps=max_steps,
                overlay=overlay,
            )
            
            recorded_files.extend([str(out_mp4), str(out_gif)])
            print(f"  Return: {result['return']:.2f}, Length: {result['length']}")
        
        # Record MPC λ=best
        if record_mpc_best and best_lambda > 0:
            print(f"Recording MPC λ={best_lambda} (seed={seed})...")
            
            config_best = CEMConfig(
                horizon=20,
                samples=512,
                elites=64,
                iterations=5,
                gamma=0.99,
                action_low=env.action_space.low,
                action_high=env.action_space.high,
                lambda_uncertainty=best_lambda,
            )
            
            planner = CEMMPC(
                ensemble=ensemble,
                reward_head=reward_head,
                config=config_best,
            )
            
            controller = create_mpc_controller(planner, lambda_uncertainty=best_lambda)
            
            out_mp4 = media_dir / f"mpc_lambda{best_lambda:.2f}_seed{seed}.mp4"
            out_gif = media_dir / f"mpc_lambda{best_lambda:.2f}_seed{seed}.gif"
            
            env.reset(seed=seed)
            result = record_episode(
                env=env,
                controller=controller,
                out_mp4=out_mp4,
                out_gif=out_gif,
                max_steps=max_steps,
                overlay=overlay,
            )
            
            recorded_files.extend([str(out_mp4), str(out_gif)])
            print(f"  Return: {result['return']:.2f}, Length: {result['length']}")
        
        env.close()
    
    # Save manifest
    manifest_path = media_dir / "manifest.json"
    manifest = {
        "env": env_name,
        "seeds": seeds,
        "best_lambda": best_lambda,
        "files": recorded_files,
    }
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    
    print(f"\n=== Recording complete ===")
    print(f"Saved {len(recorded_files)} files to {media_dir}")
    print(f"Manifest: {manifest_path}")
    
    return media_dir


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Record Hopper-v4 evaluation videos"
    )
    parser.add_argument(
        "--run_dir", type=str, required=True,
        help="Path to run directory with model checkpoints"
    )
    parser.add_argument(
        "--env", type=str, default="Hopper-v4",
        help="Environment name"
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=[0, 1, 2],
        help="Seeds to record"
    )
    parser.add_argument(
        "--max_steps", type=int, default=1000,
        help="Max steps per episode"
    )
    parser.add_argument(
        "--no_random", action="store_true",
        help="Skip random controller recording"
    )
    parser.add_argument(
        "--no_mpc_zero", action="store_true",
        help="Skip MPC λ=0 recording"
    )
    parser.add_argument(
        "--no_mpc_best", action="store_true",
        help="Skip MPC λ=best recording"
    )
    parser.add_argument(
        "--no_overlay", action="store_true",
        help="Disable text overlay"
    )
    
    args = parser.parse_args()
    
    record_hopper_videos(
        run_dir=args.run_dir,
        env_name=args.env,
        seeds=args.seeds,
        max_steps=args.max_steps,
        record_random=not args.no_random,
        record_mpc_zero=not args.no_mpc_zero,
        record_mpc_best=not args.no_mpc_best,
        show_overlay=not args.no_overlay,
    )


if __name__ == "__main__":
    main()
