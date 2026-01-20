"""
Sim-to-real gap analysis.

Compares predicted returns (in world model) vs actual returns (in real env)
to quantify model exploitation and the effectiveness of uncertainty penalties.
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
from wmhopper.planning.cem_mpc import CEMMPC, CEMConfig
from wmhopper.planning.rollout import rollout_world_model, compute_discounted_return
from wmhopper.utils.seed import set_global_seed, get_device
from wmhopper.utils.logger import save_config
from wmhopper.utils.plot import plot_sim_vs_real_gap


def analyze_sim_to_real_gap(
    ensemble: DynamicsEnsemble,
    reward_head: Optional[RewardHead] = None,
    env_name: str = "Hopper-v4",
    num_episodes: int = 5,
    max_steps: int = 200,
    horizon: int = 20,
    samples: int = 256,
    elites: int = 32,
    iterations: int = 3,
    gamma: float = 0.99,
    lambda_uncertainty: float = 0.0,
    seed: int = 42,
    output_dir: Optional[str] = None,
) -> Dict:
    """
    Detailed analysis of sim-to-real gap.
    
    For a single λ value, runs MPC and tracks:
    - Predicted return from planning (what the model expects)
    - Actual reward received (what the environment gives)
    - Step-wise prediction errors
    
    Args:
        ensemble: Trained dynamics model.
        reward_head: Optional reward predictor.
        env_name: Environment name.
        num_episodes: Number of episodes.
        max_steps: Max steps per episode.
        horizon: Planning horizon.
        samples: CEM samples.
        elites: CEM elites.
        iterations: CEM iterations.
        gamma: Discount factor.
        lambda_uncertainty: Uncertainty penalty.
        seed: Random seed.
        output_dir: Output directory.
    
    Returns:
        Dictionary with detailed gap analysis.
    """
    set_global_seed(seed)
    device = get_device()
    ensemble = ensemble.to(device)
    ensemble.eval()
    
    if reward_head is not None:
        reward_head = reward_head.to(device)
        reward_head.eval()
    
    action_low, action_high = get_action_bounds(env_name)
    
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
    
    planner = CEMMPC(ensemble, reward_head, cem_config)
    env = make_hopper_env(seed=seed)
    
    all_predicted_rewards = []
    all_actual_rewards = []
    all_prediction_errors = []
    all_uncertainty = []
    
    for ep in tqdm(range(num_episodes), desc="Gap analysis"):
        obs, _ = env.reset(seed=seed + ep)
        
        ep_predicted = []
        ep_actual = []
        ep_errors = []
        ep_uncertainty = []
        
        for step in range(max_steps):
            action, info = planner.plan(obs, warm_start=(step > 0))
            
            # Record predicted reward from planning
            # This is an estimate based on the planned trajectory
            predicted_reward = info["predicted_return"] / horizon  # Approximate per-step
            
            # Execute action
            next_obs, actual_reward, terminated, truncated, _ = env.step(action)
            
            # Prediction error
            error = predicted_reward - actual_reward
            
            ep_predicted.append(predicted_reward)
            ep_actual.append(actual_reward)
            ep_errors.append(error)
            ep_uncertainty.append(info["mean_uncertainty"])
            
            if terminated or truncated:
                break
            
            obs = next_obs
        
        all_predicted_rewards.append(ep_predicted)
        all_actual_rewards.append(ep_actual)
        all_prediction_errors.append(ep_errors)
        all_uncertainty.append(ep_uncertainty)
    
    env.close()
    
    # Aggregate statistics
    flat_predicted = np.concatenate(all_predicted_rewards)
    flat_actual = np.concatenate(all_actual_rewards)
    flat_errors = np.concatenate(all_prediction_errors)
    flat_uncertainty = np.concatenate(all_uncertainty)
    
    results = {
        "lambda_uncertainty": lambda_uncertainty,
        "num_episodes": num_episodes,
        "total_steps": len(flat_predicted),
        "mean_predicted_reward": float(flat_predicted.mean()),
        "mean_actual_reward": float(flat_actual.mean()),
        "mean_prediction_error": float(flat_errors.mean()),
        "std_prediction_error": float(flat_errors.std()),
        "mean_uncertainty": float(flat_uncertainty.mean()),
        "correlation_uncertainty_error": float(np.corrcoef(flat_uncertainty, np.abs(flat_errors))[0, 1]),
        "episode_returns": [float(sum(r)) for r in all_actual_rewards],
        "episode_predicted_returns": [float(sum(r)) for r in all_predicted_rewards],
    }
    
    # Per-episode gap
    returns = np.array(results["episode_returns"])
    predicted = np.array(results["episode_predicted_returns"])
    results["gap_mean"] = float((predicted - returns).mean())
    results["gap_std"] = float((predicted - returns).std())
    
    print(f"\nSim-to-Real Gap Analysis (λ={lambda_uncertainty}):")
    print("-" * 50)
    print(f"Mean predicted reward: {results['mean_predicted_reward']:.4f}")
    print(f"Mean actual reward: {results['mean_actual_reward']:.4f}")
    print(f"Mean prediction error: {results['mean_prediction_error']:.4f}")
    print(f"Correlation (uncertainty, |error|): {results['correlation_uncertainty_error']:.4f}")
    print(f"Episode gap: {results['gap_mean']:.2f} ± {results['gap_std']:.2f}")
    
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        with open(output_dir / "gap_analysis.json", "w") as f:
            json.dump(results, f, indent=2)
        
        # Save raw data for further analysis
        np.savez(
            output_dir / "gap_data.npz",
            predicted_rewards=flat_predicted,
            actual_rewards=flat_actual,
            prediction_errors=flat_errors,
            uncertainty=flat_uncertainty,
        )
        
        print(f"Saved to {output_dir}")
    
    return results


def generate_gap_report(
    results_per_lambda: Dict[float, Dict],
    output_dir: str,
) -> None:
    """
    Generate a comprehensive gap report comparing all λ values.
    
    Args:
        results_per_lambda: Results dictionary keyed by λ.
        output_dir: Output directory for report.
    """
    output_dir = Path(output_dir)
    
    # Create summary table
    lambdas = sorted(results_per_lambda.keys())
    
    lines = [
        "# Sim-to-Real Gap Report",
        "",
        "## Summary Table",
        "",
        "| λ | Mean Return | Predicted Return | Gap | Uncertainty |",
        "|---|------------|-----------------|-----|-------------|",
    ]
    
    for lam in lambdas:
        r = results_per_lambda[lam]
        ret = np.mean(r["episode_returns"])
        pred = np.mean(r["episode_predicted_returns"])
        gap = r["gap_mean"]
        unc = r["mean_uncertainty"]
        lines.append(f"| {lam:.2f} | {ret:.2f} | {pred:.2f} | {gap:.2f} | {unc:.4f} |")
    
    lines.extend([
        "",
        "## Key Findings",
        "",
    ])
    
    # Find best and worst
    gaps = [results_per_lambda[l]["gap_mean"] for l in lambdas]
    returns = [np.mean(results_per_lambda[l]["episode_returns"]) for l in lambdas]
    
    best_return_idx = np.argmax(returns)
    smallest_gap_idx = np.argmin(np.abs(gaps))
    
    lines.extend([
        f"- **Best real return**: λ = {lambdas[best_return_idx]:.2f} with return = {returns[best_return_idx]:.2f}",
        f"- **Smallest gap**: λ = {lambdas[smallest_gap_idx]:.2f} with gap = {gaps[smallest_gap_idx]:.2f}",
        f"- **Baseline (λ=0) gap**: {gaps[0]:.2f}",
        "",
    ])
    
    if gaps[0] > min(gaps):
        lines.append("✓ **Validated**: Non-zero λ reduces sim-to-real gap compared to baseline.")
    
    with open(output_dir / "gap_report.md", "w") as f:
        f.write("\n".join(lines))
    
    # Generate plot
    labels = [f"λ={l:.2f}" for l in lambdas]
    predicted = np.array([np.mean(results_per_lambda[l]["episode_predicted_returns"]) for l in lambdas])
    actual = np.array(returns)
    
    plot_sim_vs_real_gap(
        labels=labels,
        predicted_returns=predicted,
        real_returns=actual,
        save_path=output_dir / "gap_comparison.png",
    )


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Analyze sim-to-real gap"
    )
    parser.add_argument(
        "--model", type=str, required=True,
        help="Path to ensemble checkpoint"
    )
    parser.add_argument(
        "--reward_head", type=str, default=None,
        help="Path to reward head"
    )
    parser.add_argument(
        "--env", type=str, default="Hopper-v4",
        help="Environment name"
    )
    parser.add_argument(
        "--num_episodes", type=int, default=5,
        help="Episodes for analysis"
    )
    parser.add_argument(
        "--max_steps", type=int, default=200,
        help="Max steps per episode"
    )
    parser.add_argument(
        "--lambda_uncertainty", type=float, default=0.0,
        help="Uncertainty penalty"
    )
    parser.add_argument(
        "--output", type=str, default="runs/gap_analysis",
        help="Output directory"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed"
    )
    
    args = parser.parse_args()
    
    device = get_device()
    ensemble = DynamicsEnsemble.load(args.model, device)
    
    reward_head = None
    if args.reward_head and Path(args.reward_head).exists():
        reward_head = RewardHead(
            obs_dim=ensemble.obs_dim,
            act_dim=ensemble.act_dim
        ).to(device)
        reward_head.load_state_dict(torch.load(args.reward_head, map_location=device))
    
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_config(vars(args), output_dir / "config.json")
    
    analyze_sim_to_real_gap(
        ensemble=ensemble,
        reward_head=reward_head,
        env_name=args.env,
        num_episodes=args.num_episodes,
        max_steps=args.max_steps,
        lambda_uncertainty=args.lambda_uncertainty,
        seed=args.seed,
        output_dir=args.output,
    )


if __name__ == "__main__":
    main()
