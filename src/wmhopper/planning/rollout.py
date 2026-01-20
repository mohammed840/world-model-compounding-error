"""
Imagination rollouts in the learned world model.

Provides utilities for rolling out action sequences in the learned dynamics
model and collecting predicted rewards and uncertainty estimates.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import numpy as np

from wmhopper.models.dynamics_ensemble import DynamicsEnsemble
from wmhopper.models.reward_head import RewardHead


@dataclass
class RolloutResult:
    """Results from a world model rollout."""
    predicted_states: torch.Tensor  # (batch, horizon+1, obs_dim)
    predicted_rewards: torch.Tensor  # (batch, horizon)
    disagreements: torch.Tensor  # (batch, horizon)
    aleatoric_uncertainties: torch.Tensor  # (batch, horizon)


def rollout_world_model(
    ensemble: DynamicsEnsemble,
    initial_obs: torch.Tensor,
    action_sequences: torch.Tensor,
    reward_head: Optional[RewardHead] = None,
    horizon: Optional[int] = None,
    deterministic: bool = False,
) -> RolloutResult:
    """
    Roll out action sequences in the learned world model.
    
    Args:
        ensemble: Trained dynamics ensemble.
        initial_obs: Initial observations, shape (batch, obs_dim).
        action_sequences: Action sequences, shape (batch, horizon, act_dim).
        reward_head: Optional reward predictor.
        horizon: Rollout horizon (inferred from actions if None).
        deterministic: If True, use mean predictions instead of sampling.
    
    Returns:
        RolloutResult containing predicted states, rewards, and uncertainties.
    """
    batch_size = initial_obs.shape[0]
    obs_dim = initial_obs.shape[1]
    
    if horizon is None:
        horizon = action_sequences.shape[1]
    
    device = initial_obs.device
    
    # Allocate output tensors
    predicted_states = torch.zeros(batch_size, horizon + 1, obs_dim, device=device)
    predicted_rewards = torch.zeros(batch_size, horizon, device=device)
    disagreements = torch.zeros(batch_size, horizon, device=device)
    aleatoric_uncertainties = torch.zeros(batch_size, horizon, device=device)
    
    # Set initial states
    predicted_states[:, 0] = initial_obs
    current_obs = initial_obs
    
    # Roll out
    for t in range(horizon):
        actions = action_sequences[:, t]
        
        # Compute uncertainty before stepping
        disagreements[:, t] = ensemble.compute_disagreement(current_obs, actions)
        aleatoric_uncertainties[:, t] = ensemble.compute_aleatoric_uncertainty(current_obs, actions)
        
        # Predict next observation
        next_obs = ensemble.predict_next_obs(
            current_obs, actions,
            deterministic=deterministic,
            member_idx=None  # Random ensemble member
        )
        
        # Predict reward
        if reward_head is not None:
            pred_reward = reward_head(current_obs, actions, next_obs)
            predicted_rewards[:, t] = pred_reward.squeeze(-1)
        else:
            # Use Hopper-v4 reward approximation if no reward head
            # Hopper reward = forward_velocity + alive_bonus - control_cost
            # Approximate with forward velocity (x-velocity is part of state)
            # This is a simplified approximation
            predicted_rewards[:, t] = next_obs[:, 0] - current_obs[:, 0] + 1.0
        
        predicted_states[:, t + 1] = next_obs
        current_obs = next_obs
    
    return RolloutResult(
        predicted_states=predicted_states,
        predicted_rewards=predicted_rewards,
        disagreements=disagreements,
        aleatoric_uncertainties=aleatoric_uncertainties,
    )


def compute_discounted_return(
    rewards: torch.Tensor,
    gamma: float = 0.99,
    uncertainty_penalty: Optional[torch.Tensor] = None,
    lambda_uncertainty: float = 0.0
) -> torch.Tensor:
    """
    Compute discounted returns from reward sequences.
    
    If uncertainty_penalty is provided, modifies objective:
    J = Σ γ^t (r_t - λ * U_t)
    
    Args:
        rewards: Reward tensor of shape (batch, horizon).
        gamma: Discount factor.
        uncertainty_penalty: Optional uncertainty tensor (batch, horizon).
        lambda_uncertainty: Penalty coefficient for uncertainty.
    
    Returns:
        Returns of shape (batch,).
    """
    batch_size, horizon = rewards.shape
    device = rewards.device
    
    # Create discount factors
    discounts = torch.pow(gamma, torch.arange(horizon, device=device))
    
    # Compute discounted rewards
    if uncertainty_penalty is not None and lambda_uncertainty > 0:
        adjusted_rewards = rewards - lambda_uncertainty * uncertainty_penalty
    else:
        adjusted_rewards = rewards
    
    returns = (adjusted_rewards * discounts).sum(dim=1)
    
    return returns


def teacher_forced_rollout(
    ensemble: DynamicsEnsemble,
    true_obs: torch.Tensor,
    true_actions: torch.Tensor,
    true_next_obs: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Perform teacher-forced rollout for compounding error analysis.
    
    Uses recorded actions (not model-predicted actions) to analyze
    how prediction error compounds over horizon.
    
    Args:
        ensemble: Trained dynamics ensemble.
        true_obs: True observations (batch, horizon, obs_dim).
        true_actions: True actions (batch, horizon, act_dim).
        true_next_obs: True next observations (batch, horizon, obs_dim).
    
    Returns:
        Tuple of (predicted_obs, mse, disagreements):
        - predicted_obs: (batch, horizon, obs_dim)
        - mse: (batch, horizon) per-step MSE
        - disagreements: (batch, horizon) per-step disagreement
    """
    batch_size, horizon, obs_dim = true_obs.shape
    device = true_obs.device
    
    predicted_obs = torch.zeros_like(true_obs)
    mse = torch.zeros(batch_size, horizon, device=device)
    disagreements = torch.zeros(batch_size, horizon, device=device)
    
    # Start from true initial state
    current_obs = true_obs[:, 0]
    
    for t in range(horizon):
        actions = true_actions[:, t]
        
        # Compute uncertainty
        disagreements[:, t] = ensemble.compute_disagreement(current_obs, actions)
        
        # Predict next observation
        next_obs = ensemble.predict_next_obs(
            current_obs, actions,
            deterministic=True,  # Use mean for error analysis
        )
        
        predicted_obs[:, t] = next_obs
        
        # Compute MSE against true next observation
        true_next = true_next_obs[:, t]
        mse[:, t] = ((next_obs - true_next) ** 2).mean(dim=-1)
        
        # Use predicted observation for next step (open-loop rollout)
        current_obs = next_obs
    
    return predicted_obs, mse, disagreements
