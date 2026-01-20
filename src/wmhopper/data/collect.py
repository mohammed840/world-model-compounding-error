"""
Data collection from Hopper-v4 environment.

Implements a two-phase collection strategy:
1. Random actions for coverage
2. SAC-based collection for walking behavior
"""

import argparse
from pathlib import Path
from typing import Optional

import numpy as np
from tqdm import tqdm

from wmhopper.data.replay import ReplayBuffer
from wmhopper.envs.make_env import make_hopper_env, get_env_dims
from wmhopper.utils.seed import set_global_seed
from wmhopper.utils.logger import save_config


def collect_random_data(
    env,
    buffer: ReplayBuffer,
    num_transitions: int,
    seed: Optional[int] = None
) -> int:
    """
    Collect data using random actions.
    
    Args:
        env: Gymnasium environment.
        buffer: ReplayBuffer to store transitions.
        num_transitions: Number of transitions to collect.
        seed: Optional random seed.
    
    Returns:
        Number of transitions actually collected.
    """
    obs, _ = env.reset(seed=seed)
    collected = 0
    new_episode = True
    
    pbar = tqdm(total=num_transitions, desc="Random collection")
    
    while collected < num_transitions:
        action = env.action_space.sample()
        next_obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        
        buffer.add(obs, action, reward, next_obs, done, new_episode=new_episode)
        collected += 1
        new_episode = False
        pbar.update(1)
        
        if done:
            obs, _ = env.reset()
            new_episode = True
        else:
            obs = next_obs
    
    pbar.close()
    return collected


def collect_sac_data(
    env,
    buffer: ReplayBuffer,
    num_transitions: int,
    sac_model_path: Optional[str] = None,
    train_steps: int = 50000,
    seed: Optional[int] = None
) -> int:
    """
    Collect data using a trained SAC policy for better coverage.
    
    If no model path is provided, trains a new SAC model first.
    
    Args:
        env: Gymnasium environment.
        buffer: ReplayBuffer to store transitions.
        num_transitions: Number of transitions to collect.
        sac_model_path: Optional path to pre-trained SAC model.
        train_steps: Steps to train SAC if no model provided.
        seed: Optional random seed.
    
    Returns:
        Number of transitions actually collected.
    """
    try:
        from stable_baselines3 import SAC
        from stable_baselines3.common.env_util import make_vec_env
    except ImportError:
        print("WARNING: stable-baselines3 not available. Falling back to random collection.")
        return collect_random_data(env, buffer, num_transitions, seed)
    
    # Train or load SAC model
    if sac_model_path is not None and Path(sac_model_path).exists():
        print(f"Loading SAC model from {sac_model_path}")
        model = SAC.load(sac_model_path)
        model.set_env(env)
    else:
        print(f"Training SAC for {train_steps} steps...")
        model = SAC(
            "MlpPolicy",
            env,
            verbose=1,
            seed=seed,
            learning_rate=3e-4,
            buffer_size=100000,
            batch_size=256,
            gamma=0.99,
            tau=0.005,
        )
        model.learn(total_timesteps=train_steps, progress_bar=False)
        print(f"SAC training completed ({train_steps} steps)")
        
        if sac_model_path:
            model.save(sac_model_path)
            print(f"Saved SAC model to {sac_model_path}")
    
    # Collect data with trained policy
    obs, _ = env.reset(seed=seed)
    collected = 0
    new_episode = True
    
    pbar = tqdm(total=num_transitions, desc="SAC collection")
    
    while collected < num_transitions:
        action, _ = model.predict(obs, deterministic=False)
        next_obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        
        buffer.add(obs, action, reward, next_obs, done, new_episode=new_episode)
        collected += 1
        new_episode = False
        pbar.update(1)
        
        if done:
            obs, _ = env.reset()
            new_episode = True
        else:
            obs = next_obs
    
    pbar.close()
    return collected


def collect_mixed_data(
    env_name: str = "Hopper-v4",
    total_transitions: int = 1_000_000,
    random_ratio: float = 0.3,
    output_path: str = "buffer.npz",
    sac_model_path: Optional[str] = None,
    sac_train_steps: int = 50000,
    seed: int = 42
) -> ReplayBuffer:
    """
    Collect a mixed dataset with random and SAC-based collection.
    
    Args:
        env_name: Gymnasium environment name.
        total_transitions: Total number of transitions to collect.
        random_ratio: Fraction of data from random actions.
        output_path: Path to save the buffer.
        sac_model_path: Optional path to SAC model.
        sac_train_steps: Steps to train SAC if needed.
        seed: Random seed.
    
    Returns:
        ReplayBuffer with collected data.
    """
    set_global_seed(seed)
    
    # Get environment dimensions
    obs_dim, act_dim = get_env_dims(env_name)
    
    # Create buffer
    buffer = ReplayBuffer(
        capacity=total_transitions,
        obs_dim=obs_dim,
        act_dim=act_dim,
        seed=seed
    )
    
    # Calculate split
    random_transitions = int(total_transitions * random_ratio)
    sac_transitions = total_transitions - random_transitions
    
    print(f"Collecting {random_transitions} random + {sac_transitions} SAC transitions")
    
    # Phase 1: Random collection
    env = make_hopper_env(seed=seed)
    collected_random = collect_random_data(env, buffer, random_transitions, seed)
    env.close()
    
    # Phase 2: SAC collection
    env = make_hopper_env(seed=seed + 1000)
    collected_sac = collect_sac_data(
        env, buffer, sac_transitions,
        sac_model_path=sac_model_path,
        train_steps=sac_train_steps,
        seed=seed
    )
    env.close()
    
    # Save buffer with metadata
    metadata = {
        "env_name": env_name,
        "total_transitions": len(buffer),
        "random_transitions": collected_random,
        "sac_transitions": collected_sac,
        "obs_dim": obs_dim,
        "act_dim": act_dim,
        "seed": seed,
        "random_ratio": random_ratio,
    }
    buffer.save(output_path, metadata=metadata)
    
    return buffer


def main():
    """CLI entry point for data collection."""
    parser = argparse.ArgumentParser(
        description="Collect data from Hopper-v4 environment"
    )
    parser.add_argument(
        "--env", type=str, default="Hopper-v4",
        help="Gymnasium environment name"
    )
    parser.add_argument(
        "--num_transitions", type=int, default=100_000,
        help="Total number of transitions to collect"
    )
    parser.add_argument(
        "--random_ratio", type=float, default=0.3,
        help="Fraction of data from random actions"
    )
    parser.add_argument(
        "--output", type=str, default="runs/data/buffer.npz",
        help="Path to save the buffer"
    )
    parser.add_argument(
        "--sac_model", type=str, default=None,
        help="Path to pre-trained SAC model (optional)"
    )
    parser.add_argument(
        "--sac_train_steps", type=int, default=50000,
        help="Steps to train SAC if no model provided"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed"
    )
    
    args = parser.parse_args()
    
    # Create output directory
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Save configuration
    config = vars(args)
    save_config(config, output_path.parent / "collect_config.json")
    
    # Collect data
    buffer = collect_mixed_data(
        env_name=args.env,
        total_transitions=args.num_transitions,
        random_ratio=args.random_ratio,
        output_path=str(output_path),
        sac_model_path=args.sac_model,
        sac_train_steps=args.sac_train_steps,
        seed=args.seed
    )
    
    print(f"\nData collection complete!")
    print(f"Buffer: {buffer}")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()
