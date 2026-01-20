"""
Uncertainty penalty sweep experiment.

Evaluates the effect of different λ (uncertainty penalty coefficient) values
on MPC performance, validating the claim that moderate λ reduces model
exploitation and improves real environment performance.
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
from wmhopper.experiments.mpc_eval import evaluate_mpc
from wmhopper.utils.seed import set_global_seed, get_device
from wmhopper.utils.logger import save_config
from wmhopper.utils.plot import plot_penalty_sweep, plot_sim_vs_real_gap


def run_penalty_sweep(
    ensemble: DynamicsEnsemble,
    reward_head: Optional[RewardHead] = None,
    env_name: str = "Hopper-v4",
    lambdas: List[float] = [0.0, 0.05, 0.1, 0.2, 0.4],
    num_episodes: int = 10,
    max_steps: int = 1000,
    horizon: int = 20,
    samples: int = 512,
    elites: int = 64,
    iterations: int = 5,
    gamma: float = 0.99,
    seed: int = 42,
    output_dir: Optional[str] = None,
) -> Dict:
    """
    Run uncertainty penalty sweep experiment.
    
    Evaluates MPC performance for each λ value and identifies the optimal
    penalty coefficient.
    
    Research claim to validate:
    - λ=0 often exploits model error, yielding larger sim-to-real gap
    - Moderate λ reduces exploitation and improves real env performance
    
    Args:
        ensemble: Trained dynamics ensemble.
        reward_head: Optional reward head.
        env_name: Environment name.
        lambdas: List of λ values to evaluate.
        num_episodes: Episodes per λ value.
        max_steps: Max steps per episode.
        horizon: CEM horizon.
        samples: CEM samples.
        elites: CEM elites.
        iterations: CEM iterations.
        gamma: Discount factor.
        seed: Random seed.
        output_dir: Directory to save results.
    
    Returns:
        Dictionary with sweep results.
    """
    set_global_seed(seed)
    device = get_device()
    
    print("=" * 60)
    print("UNCERTAINTY PENALTY SWEEP EXPERIMENT")
    print("=" * 60)
    print(f"Testing λ values: {lambdas}")
    print(f"Episodes per λ: {num_episodes}")
    print()
    
    results_per_lambda = {}
    all_returns = []
    all_predicted_returns = []
    
    for lam in lambdas:
        print(f"\n{'='*60}")
        print(f"Evaluating λ = {lam}")
        print("=" * 60)
        
        # Create output subdir for this lambda
        lambda_output = None
        if output_dir:
            lambda_output = str(Path(output_dir) / f"lambda_{lam:.2f}")
        
        results = evaluate_mpc(
            ensemble=ensemble,
            reward_head=reward_head,
            env_name=env_name,
            num_episodes=num_episodes,
            max_steps=max_steps,
            horizon=horizon,
            samples=samples,
            elites=elites,
            iterations=iterations,
            gamma=gamma,
            lambda_uncertainty=lam,
            seed=seed,
            output_dir=lambda_output,
            save_rollouts=True,
        )
        
        results_per_lambda[lam] = results
        all_returns.append(results["mean_return"])
        all_predicted_returns.append(results["mean_predicted_return"])
    
    # Aggregate results
    returns_mean = np.array(all_returns)
    returns_std = np.array([results_per_lambda[l]["std_return"] for l in lambdas])
    predicted_returns = np.array(all_predicted_returns)
    gaps = predicted_returns - returns_mean
    
    # Find best lambda
    best_idx = np.argmax(returns_mean)
    best_lambda = lambdas[best_idx]
    
    sweep_results = {
        "lambdas": lambdas,
        "returns_mean": returns_mean.tolist(),
        "returns_std": returns_std.tolist(),
        "predicted_returns": predicted_returns.tolist(),
        "gaps": gaps.tolist(),
        "best_lambda": best_lambda,
        "best_return": float(returns_mean[best_idx]),
        "baseline_return": float(returns_mean[0]),  # λ=0
        "improvement_over_baseline": float(returns_mean[best_idx] - returns_mean[0]),
        "per_lambda_results": {str(l): r for l, r in results_per_lambda.items()},
    }
    
    # Print summary
    print("\n" + "=" * 60)
    print("PENALTY SWEEP SUMMARY")
    print("=" * 60)
    print(f"\n{'λ':>8} | {'Return':>12} | {'Predicted':>12} | {'Gap':>10}")
    print("-" * 50)
    for i, lam in enumerate(lambdas):
        marker = " *" if lam == best_lambda else ""
        print(f"{lam:>8.2f} | {returns_mean[i]:>10.2f} ± {returns_std[i]:>4.2f} | "
              f"{predicted_returns[i]:>12.2f} | {gaps[i]:>10.2f}{marker}")
    
    print(f"\n✓ Best λ = {best_lambda} with return = {returns_mean[best_idx]:.2f}")
    print(f"✓ Improvement over baseline (λ=0): {sweep_results['improvement_over_baseline']:.2f}")
    
    # Analyze exploitation hypothesis
    if gaps[0] > gaps[best_idx]:
        print(f"\n✓ VALIDATED: λ=0 has larger sim-to-real gap ({gaps[0]:.2f}) "
              f"than best λ ({gaps[best_idx]:.2f})")
    else:
        print(f"\n⚠ Hypothesis not clearly validated for this run")
    
    # Save results and plots
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save aggregate results
        with open(output_dir / "sweep_results.json", "w") as f:
            # Make it JSON serializable
            serializable = {k: v for k, v in sweep_results.items() 
                          if k != "per_lambda_results"}
            json.dump(serializable, f, indent=2)
        
        # Generate plots
        plot_penalty_sweep(
            lambdas=lambdas,
            returns_mean=returns_mean,
            returns_std=returns_std,
            save_path=output_dir / "penalty_sweep.png",
            title="Real Environment Return vs Uncertainty Penalty λ"
        )
        
        plot_sim_vs_real_gap(
            labels=[f"λ={l}" for l in lambdas],
            predicted_returns=predicted_returns,
            real_returns=returns_mean,
            save_path=output_dir / "sim_vs_real_gap.png",
        )
        
        print(f"\nSaved results and plots to {output_dir}")
    
    return sweep_results


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Run uncertainty penalty sweep"
    )
    parser.add_argument(
        "--model", type=str, required=True,
        help="Path to ensemble checkpoint"
    )
    parser.add_argument(
        "--reward_head", type=str, default=None,
        help="Path to reward head checkpoint"
    )
    parser.add_argument(
        "--env", type=str, default="Hopper-v4",
        help="Environment name"
    )
    parser.add_argument(
        "--lambdas", type=float, nargs="+", 
        default=[0.0, 0.05, 0.1, 0.2, 0.4],
        help="Lambda values to sweep"
    )
    parser.add_argument(
        "--num_episodes", type=int, default=10,
        help="Episodes per lambda"
    )
    parser.add_argument(
        "--max_steps", type=int, default=1000,
        help="Max steps per episode"
    )
    parser.add_argument(
        "--horizon", type=int, default=20,
        help="CEM horizon"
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
        "--output", type=str, default="runs/penalty_sweep",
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
    
    # Run sweep
    run_penalty_sweep(
        ensemble=ensemble,
        reward_head=reward_head,
        env_name=args.env,
        lambdas=args.lambdas,
        num_episodes=args.num_episodes,
        max_steps=args.max_steps,
        horizon=args.horizon,
        samples=args.samples,
        elites=args.elites,
        iterations=args.iterations,
        gamma=args.gamma,
        seed=args.seed,
        output_dir=args.output,
    )


if __name__ == "__main__":
    main()
