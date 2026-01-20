"""
Reproducibility utilities for seeding random number generators.
"""

import random
import numpy as np
import torch


def set_global_seed(seed: int) -> None:
    """
    Set global random seed for reproducibility across all libraries.
    
    Args:
        seed: Integer seed value for random number generators.
    
    Note:
        For full reproducibility on MPS/CUDA, you may also need to set:
        - torch.backends.cudnn.deterministic = True
        - torch.backends.cudnn.benchmark = False
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    # Handle CUDA if available
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    
    # Handle MPS (Apple Silicon)
    if torch.backends.mps.is_available():
        # MPS doesn't have a separate manual_seed, uses torch.manual_seed
        pass


def get_device() -> torch.device:
    """
    Get the best available device for PyTorch operations.
    
    Returns:
        torch.device: MPS if available (Apple Silicon), else CUDA if available, else CPU.
    """
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")


def seed_env(env, seed: int) -> None:
    """
    Seed a Gymnasium environment.
    
    Args:
        env: Gymnasium environment instance.
        seed: Integer seed value.
    """
    env.reset(seed=seed)
    env.action_space.seed(seed)
    env.observation_space.seed(seed)
