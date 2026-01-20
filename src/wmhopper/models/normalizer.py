"""
Running normalization for observations and actions.

Maintains running mean and standard deviation estimates for online normalization
during training and inference.
"""

from pathlib import Path
from typing import Dict, Union

import numpy as np
import torch
import torch.nn as nn


class RunningNormalizer(nn.Module):
    """
    Running mean/std normalizer for neural network inputs.
    
    Uses Welford's online algorithm for numerically stable updates.
    Normalization: x_norm = (x - mean) / (std + eps)
    
    Attributes:
        dim: Dimension of the input to normalize.
        eps: Small constant for numerical stability.
    """
    
    def __init__(self, dim: int, eps: float = 1e-8):
        """
        Initialize the normalizer.
        
        Args:
            dim: Input dimension.
            eps: Small constant added to std for stability.
        """
        super().__init__()
        self.dim = dim
        self.eps = eps
        
        # Register buffers so they're saved with model state
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(0.0))
    
    def update(self, x: torch.Tensor) -> None:
        """
        Update running statistics with new data.
        
        Uses Welford's online algorithm for numerical stability.
        
        Args:
            x: Input tensor of shape (batch_size, dim).
        """
        batch_mean = x.mean(dim=0)
        batch_var = x.var(dim=0, unbiased=False)
        batch_count = x.shape[0]
        
        # Welford's online update
        delta = batch_mean - self.mean
        total_count = self.count + batch_count
        
        self.mean = self.mean + delta * batch_count / total_count
        
        # Update variance
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta**2 * self.count * batch_count / total_count
        self.var = m2 / total_count
        
        self.count = total_count
    
    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        """
        Normalize input using running statistics.
        
        Args:
            x: Input tensor.
        
        Returns:
            Normalized tensor.
        """
        std = torch.sqrt(self.var + self.eps)
        return (x - self.mean) / std
    
    def denormalize(self, x_norm: torch.Tensor) -> torch.Tensor:
        """
        Denormalize input back to original scale.
        
        Args:
            x_norm: Normalized tensor.
        
        Returns:
            Denormalized tensor.
        """
        std = torch.sqrt(self.var + self.eps)
        return x_norm * std + self.mean
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass applies normalization."""
        return self.normalize(x)
    
    def get_stats(self) -> Dict[str, np.ndarray]:
        """Get current statistics as numpy arrays."""
        return {
            "mean": self.mean.cpu().numpy(),
            "var": self.var.cpu().numpy(),
            "count": self.count.cpu().numpy(),
        }
    
    def set_stats(self, stats: Dict[str, np.ndarray]) -> None:
        """Set statistics from numpy arrays."""
        self.mean.copy_(torch.from_numpy(stats["mean"]))
        self.var.copy_(torch.from_numpy(stats["var"]))
        self.count.copy_(torch.tensor(stats["count"]))


class InputNormalizer:
    """
    Combined normalizer for observations and actions.
    
    Attributes:
        obs_normalizer: Normalizer for observations.
        act_normalizer: Normalizer for actions.
    """
    
    def __init__(self, obs_dim: int, act_dim: int, eps: float = 1e-8):
        """
        Initialize combined normalizer.
        
        Args:
            obs_dim: Observation dimension.
            act_dim: Action dimension.
            eps: Numerical stability constant.
        """
        self.obs_normalizer = RunningNormalizer(obs_dim, eps)
        self.act_normalizer = RunningNormalizer(act_dim, eps)
    
    def update(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor
    ) -> None:
        """Update both normalizers."""
        self.obs_normalizer.update(obs)
        self.act_normalizer.update(actions)
    
    def normalize_obs(self, obs: torch.Tensor) -> torch.Tensor:
        """Normalize observations."""
        return self.obs_normalizer.normalize(obs)
    
    def normalize_actions(self, actions: torch.Tensor) -> torch.Tensor:
        """Normalize actions."""
        return self.act_normalizer.normalize(actions)
    
    def denormalize_obs(self, obs_norm: torch.Tensor) -> torch.Tensor:
        """Denormalize observations."""
        return self.obs_normalizer.denormalize(obs_norm)
    
    def to(self, device: torch.device) -> "InputNormalizer":
        """Move normalizers to device."""
        self.obs_normalizer = self.obs_normalizer.to(device)
        self.act_normalizer = self.act_normalizer.to(device)
        return self
    
    def state_dict(self) -> Dict:
        """Get state dict for saving."""
        return {
            "obs_normalizer": self.obs_normalizer.state_dict(),
            "act_normalizer": self.act_normalizer.state_dict(),
        }
    
    def load_state_dict(self, state_dict: Dict) -> None:
        """Load state dict."""
        self.obs_normalizer.load_state_dict(state_dict["obs_normalizer"])
        self.act_normalizer.load_state_dict(state_dict["act_normalizer"])
