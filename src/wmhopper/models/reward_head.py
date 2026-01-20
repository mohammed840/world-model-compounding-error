"""
Reward prediction head for the world model.

Learns to predict rewards from (state, action, next_state) tuples.
"""

from typing import List, Optional, Tuple

import torch
import torch.nn as nn


class RewardHead(nn.Module):
    """
    MLP head for predicting rewards.
    
    Architecture: [s, a, s'] -> hidden layers -> reward
    """
    
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dims: List[int] = [256, 256],
        activation: str = "relu"
    ):
        """
        Initialize the reward head.
        
        Args:
            obs_dim: Observation dimension.
            act_dim: Action dimension.
            hidden_dims: Hidden layer dimensions.
            activation: Activation function.
        """
        super().__init__()
        
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        
        # Input: [s, a, s'] or [s, a]
        input_dim = obs_dim + act_dim + obs_dim  # Full input
        
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if activation == "relu":
                layers.append(nn.ReLU())
            elif activation == "swish":
                layers.append(nn.SiLU())
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, 1))
        self.network = nn.Sequential(*layers)
        
        # Initialize output layer
        nn.init.xavier_uniform_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)
    
    def forward(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        next_obs: torch.Tensor
    ) -> torch.Tensor:
        """
        Predict reward.
        
        Args:
            obs: Current observation (batch, obs_dim).
            action: Action taken (batch, act_dim).
            next_obs: Next observation (batch, obs_dim).
        
        Returns:
            Predicted reward (batch, 1).
        """
        x = torch.cat([obs, action, next_obs], dim=-1)
        return self.network(x)
    
    def loss(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        next_obs: torch.Tensor,
        target_reward: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute MSE loss for reward prediction.
        
        Args:
            obs: Current observations.
            action: Actions.
            next_obs: Next observations.
            target_reward: True rewards (batch,) or (batch, 1).
        
        Returns:
            Scalar loss tensor.
        """
        pred_reward = self.forward(obs, action, next_obs)
        
        if target_reward.dim() == 1:
            target_reward = target_reward.unsqueeze(-1)
        
        return nn.functional.mse_loss(pred_reward, target_reward)
