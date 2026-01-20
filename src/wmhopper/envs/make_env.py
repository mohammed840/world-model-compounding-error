"""
Gymnasium Hopper-v4 environment factory.
"""

from typing import Optional

import gymnasium as gym


def make_hopper_env(
    seed: Optional[int] = None,
    render_mode: Optional[str] = None,
) -> gym.Env:
    """
    Create a Hopper-v4 MuJoCo environment.
    
    Uses the standard Gymnasium API:
    - reset() returns (obs, info)
    - step() returns (obs, reward, terminated, truncated, info)
    
    Args:
        seed: Optional random seed for reproducibility.
        render_mode: Optional render mode ('human', 'rgb_array', None).
    
    Returns:
        Gymnasium Hopper-v4 environment instance.
    
    Example:
        >>> env = make_hopper_env(seed=42)
        >>> obs, info = env.reset()
        >>> print(f"Obs dim: {obs.shape}, Action dim: {env.action_space.shape}")
        Obs dim: (11,), Action dim: (3,)
    """
    env = gym.make("Hopper-v4", render_mode=render_mode)
    
    if seed is not None:
        env.reset(seed=seed)
        env.action_space.seed(seed)
        env.observation_space.seed(seed)
    
    return env


def get_env_dims(env_name: str = "Hopper-v4") -> tuple:
    """
    Get observation and action dimensions for an environment.
    
    Args:
        env_name: Name of the Gymnasium environment.
    
    Returns:
        Tuple of (obs_dim, act_dim).
    """
    env = gym.make(env_name)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    env.close()
    return obs_dim, act_dim


def get_action_bounds(env_name: str = "Hopper-v4") -> tuple:
    """
    Get action bounds for an environment.
    
    Args:
        env_name: Name of the Gymnasium environment.
    
    Returns:
        Tuple of (action_low, action_high) as numpy arrays.
    """
    env = gym.make(env_name)
    action_low = env.action_space.low
    action_high = env.action_space.high
    env.close()
    return action_low, action_high
