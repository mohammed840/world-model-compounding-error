"""
MPC evaluation in real Hopper-v4 environment.

Runs CEM-MPC with a trained world model and evaluates returns.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from tqdm import tqdm

from wmhopper.envs.make_env import make_hopper_env, get_action_bounds
from wmhopper.models.dynamics_ensemble import DynamicsEnsemble
from wmhopper.models.reward_head import RewardHead
from wmhopper.planning.cem_mpc import CEMMPC, CEMConfig, run_mpc_episode
from wmhopper.utils.seed import set_global_seed, get_device
from wmhopper.utils.logger import Logger, save_config


def evaluate_mpc(
    ensemble: DynamicsEnsemble,
    reward_head: Optional[RewardHead] = None,
    env_name: str = "Hopper-v4",
    num_episodes: int = 10,
    max_steps: int = 1000,
    horizon: int = 20,
    samples: int = 512,
    elites: int = 64,
    iterations: int = 5,
    gamma: float = 0.99,
    lambda_uncertainty: float = 0.0,
    seed: int = 42,
    output_dir: Optional[str] = None,
    save_rollouts: bool = True,
) -> Dict:
    """
    Evaluate CEM-MPC in real environment.
    
    Args:
        ensemble: Trained dynamics ensemble.
        reward_head: Optional reward head.
        env_name: Gymnasium environment name.
        num_episodes: Number of evaluation episodes.
        max_steps: Maximum steps per episode.
        horizon: CEM planning horizon.
        samples: CEM samples per iteration.
        elites: CEM elite count.
        iterations: CEM iterations.
        gamma: Discount factor.
        lambda_uncertainty: Uncertainty penalty coefficient.
        seed: Random seed.
        output_dir: Directory to save results.
        save_rollouts: Whether to save episode rollouts.
    
    Returns:
        Dictionary with evaluation results.
    """
    set_global_seed(seed)
    device = get_device()
    ensemble = ensemble.to(device)
    ensemble.eval()
    
    if reward_head is not None:
        reward_head = reward_head.to(device)
        reward_head.eval()
    
    # Get action bounds
    action_low, action_high = get_action_bounds(env_name)
    
    # Create CEM config
    cem_config = CEMConfig(
        horizon=horizon,
        samples=samples,
        elites=elites,
        iterations=iterations,
        gamma=gamma,
        lambda_uncertainty=lambda_uncertainty,
        action_low=action_low,
        action_high=action_high,
    )
    
    # Run episodes
    env = make_hopper_env(seed=seed)
    
    episode_returns = []
    episode_lengths = []
    episode_predicted_returns = []
    all_step_infos = []
    
    for ep in tqdm(range(num_episodes), desc=f"MPC eval (λ={lambda_uncertainty})"):
        # Reset environment with different seed for each episode
        env.reset(seed=seed + ep)
        
        episode_return, step_infos = run_mpc_episode(
            env=env,
            ensemble=ensemble,
            reward_head=reward_head,
            config=cem_config,
            max_steps=max_steps,
        )
        
        episode_returns.append(episode_return)
        episode_lengths.append(len(step_infos))
        
        # Sum predicted returns (first step's prediction for each action)
        predicted_return = sum(s["predicted_return"] for s in step_infos)
        episode_predicted_returns.append(predicted_return)
        
        if save_rollouts:
            all_step_infos.append(step_infos)
    
    env.close()
    
    # Compute statistics
    results = {
        "lambda_uncertainty": lambda_uncertainty,
        "num_episodes": num_episodes,
        "episode_returns": episode_returns,
        "episode_lengths": episode_lengths,
        "episode_predicted_returns": episode_predicted_returns,
        "mean_return": np.mean(episode_returns),
        "std_return": np.std(episode_returns),
        "mean_length": np.mean(episode_lengths),
        "mean_predicted_return": np.mean(episode_predicted_returns),
        "sim_to_real_gap": np.mean(episode_predicted_returns) - np.mean(episode_returns),
    }
    
    print(f"\nMPC Evaluation Results (λ={lambda_uncertainty}):")
    print("-" * 50)
    print(f"Mean return: {results['mean_return']:.2f} ± {results['std_return']:.2f}")
    print(f"Mean length: {results['mean_length']:.1f}")
    print(f"Mean predicted return: {results['mean_predicted_return']:.2f}")
    print(f"Sim-to-real gap: {results['sim_to_real_gap']:.2f}")
    
    # Save results
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        with open(output_dir / "eval_results.json", "w") as f:
            # Convert numpy types for JSON
            serializable = {k: float(v) if isinstance(v, np.floating) else v 
                          for k, v in results.items()}
            serializable["episode_returns"] = [float(x) for x in episode_returns]
            serializable["episode_lengths"] = [int(x) for x in episode_lengths]
            serializable["episode_predicted_returns"] = [float(x) for x in episode_predicted_returns]
            json.dump(serializable, f, indent=2)
        
        if save_rollouts:
            np.savez_compressed(
                output_dir / "rollouts.npz",
                step_infos=np.array(all_step_infos, dtype=object),
            )
        
        print(f"Saved results to {output_dir}")
    
    return results


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Evaluate MPC with world model"
    )
    parser.add_argument(
        "--model", type=str, required=True,
        help="Path to ensemble checkpoint"
    )
    parser.add_argument(
        "--reward_head", type=str, default=None,
        help="Path to reward head checkpoint (optional)"
    )
    parser.add_argument(
        "--env", type=str, default="Hopper-v4",
        help="Environment name"
    )
    parser.add_argument(
        "--num_episodes", type=int, default=10,
        help="Number of evaluation episodes"
    )
    parser.add_argument(
        "--max_steps", type=int, default=1000,
        help="Maximum steps per episode"
    )
    parser.add_argument(
        "--horizon", type=int, default=20,
        help="CEM planning horizon"
    )
    parser.add_argument(
        "--samples", type=int, default=512,
        help="CEM samples"
    )
    parser.add_argument(
        "--elites", type=int, default=64,
        help="CEM elites"
    )
    parser.add_argument(
        "--iterations", type=int, default=5,
        help="CEM iterations"
    )
    parser.add_argument(
        "--gamma", type=float, default=0.99,
        help="Discount factor"
    )
    parser.add_argument(
        "--lambda_uncertainty", type=float, default=0.0,
        help="Uncertainty penalty coefficient"
    )
    parser.add_argument(
        "--output", type=str, default="runs/mpc_eval",
        help="Output directory"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed"
    )
    
    args = parser.parse_args()
    
    # Load models
    device = get_device()
    ensemble = DynamicsEnsemble.load(args.model, device)
    
    reward_head = None
    if args.reward_head and Path(args.reward_head).exists():
        reward_head = RewardHead(
            obs_dim=ensemble.obs_dim,
            act_dim=ensemble.act_dim
        ).to(device)
        reward_head.load_state_dict(torch.load(args.reward_head, map_location=device))
    
    # Save config
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_config(vars(args), output_dir / "config.json")
    
    # Run evaluation
    evaluate_mpc(
        ensemble=ensemble,
        reward_head=reward_head,
        env_name=args.env,
        num_episodes=args.num_episodes,
        max_steps=args.max_steps,
        horizon=args.horizon,
        samples=args.samples,
        elites=args.elites,
        iterations=args.iterations,
        gamma=args.gamma,
        lambda_uncertainty=args.lambda_uncertainty,
        seed=args.seed,
        output_dir=args.output,
    )


if __name__ == "__main__":
    main()
