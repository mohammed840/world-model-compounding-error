"""
Cross-Entropy Method (CEM) Model Predictive Control.

Implements MPC with CEM optimization for action selection using a learned
world model. Supports error-aware planning via uncertainty penalties.
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
import torch

from wmhopper.models.dynamics_ensemble import DynamicsEnsemble
from wmhopper.models.reward_head import RewardHead
from wmhopper.planning.rollout import rollout_world_model, compute_discounted_return


@dataclass
class CEMConfig:
    """Configuration for CEM-MPC planner."""
    horizon: int = 20            # Planning horizon H
    samples: int = 512           # Number of action sequences K
    elites: int = 64             # Number of elite samples M
    iterations: int = 5          # CEM iterations I
    gamma: float = 0.99          # Discount factor
    lambda_uncertainty: float = 0.0  # Uncertainty penalty coefficient
    action_low: np.ndarray = field(default_factory=lambda: np.array([-1.0, -1.0, -1.0]))
    action_high: np.ndarray = field(default_factory=lambda: np.array([1.0, 1.0, 1.0]))
    momentum: float = 0.0        # Momentum for Gaussian updates
    init_std: float = 0.5        # Initial action standard deviation


class CEMMPC:
    """
    Model Predictive Control with Cross-Entropy Method optimization.
    
    At each environment step:
    1. Sample K action sequences from a Gaussian distribution
    2. Roll out each sequence in the learned world model
    3. Evaluate returns (with optional uncertainty penalty)
    4. Keep M elite sequences and refit Gaussian
    5. Repeat for I iterations
    6. Execute first action of the best sequence
    
    Key feature: Error-aware planning via uncertainty penalty:
    J = Σ γ^t (r̂_t - λ·U_t)
    
    where U_t is ensemble disagreement (epistemic uncertainty proxy).
    
    Attributes:
        ensemble: Trained dynamics ensemble.
        reward_head: Optional reward predictor.
        config: CEM configuration.
    """
    
    def __init__(
        self,
        ensemble: DynamicsEnsemble,
        reward_head: Optional[RewardHead] = None,
        config: Optional[CEMConfig] = None,
    ):
        """
        Initialize CEM-MPC planner.
        
        Args:
            ensemble: Trained dynamics ensemble.
            reward_head: Optional reward prediction head.
            config: CEM configuration (uses defaults if None).
        """
        self.ensemble = ensemble
        self.reward_head = reward_head
        self.config = config or CEMConfig()
        
        # Get device from ensemble
        self.device = next(ensemble.parameters()).device
        
        # Convert action bounds to tensors
        self.action_low = torch.from_numpy(self.config.action_low).float().to(self.device)
        self.action_high = torch.from_numpy(self.config.action_high).float().to(self.device)
        self.act_dim = len(self.config.action_low)
        
        # Initialize Gaussian parameters for action distribution
        self._reset_distribution()
        
        # Tracking for analysis
        self.last_candidates = None
        self.last_returns = None
        self.last_uncertainties = None
    
    def _reset_distribution(self) -> None:
        """Reset action distribution to initial state."""
        self.mean = torch.zeros(
            self.config.horizon, self.act_dim, device=self.device
        )
        self.std = torch.full(
            (self.config.horizon, self.act_dim),
            self.config.init_std,
            device=self.device
        )
    
    @torch.no_grad()
    def plan(
        self,
        obs: np.ndarray,
        warm_start: bool = True,
    ) -> Tuple[np.ndarray, dict]:
        """
        Plan the next action using CEM.
        
        Args:
            obs: Current observation (obs_dim,).
            warm_start: Whether to warm-start from previous solution.
        
        Returns:
            Tuple of (action, info_dict).
            action: Best action to execute (act_dim,).
            info_dict: Contains predicted_return, uncertainty, candidates.
        """
        self.ensemble.eval()
        if self.reward_head is not None:
            self.reward_head.eval()
        
        # Convert observation to tensor
        obs_tensor = torch.from_numpy(obs).float().to(self.device)
        obs_batch = obs_tensor.unsqueeze(0).expand(self.config.samples, -1)
        
        # Warm start: shift mean by one step
        if warm_start:
            self.mean = torch.roll(self.mean, -1, dims=0)
            self.mean[-1] = 0.0  # Reset last step to zero
        else:
            self._reset_distribution()
        
        # CEM optimization loop
        for iteration in range(self.config.iterations):
            # Sample action sequences: (samples, horizon, act_dim)
            noise = torch.randn(
                self.config.samples, self.config.horizon, self.act_dim,
                device=self.device
            )
            action_sequences = self.mean + noise * self.std
            
            # Clip to action bounds
            action_sequences = torch.clamp(
                action_sequences,
                self.action_low,
                self.action_high
            )
            
            # Roll out in world model
            rollout = rollout_world_model(
                self.ensemble,
                obs_batch,
                action_sequences,
                reward_head=self.reward_head,
                deterministic=False,
            )
            
            # Compute returns with uncertainty penalty
            returns = compute_discounted_return(
                rollout.predicted_rewards,
                gamma=self.config.gamma,
                uncertainty_penalty=rollout.disagreements,
                lambda_uncertainty=self.config.lambda_uncertainty,
            )
            
            # Select elite samples
            elite_indices = torch.topk(returns, self.config.elites).indices
            elite_actions = action_sequences[elite_indices]  # (elites, horizon, act_dim)
            
            # Refit Gaussian to elites
            new_mean = elite_actions.mean(dim=0)
            new_std = elite_actions.std(dim=0)
            
            # Apply momentum
            if self.config.momentum > 0:
                self.mean = self.config.momentum * self.mean + (1 - self.config.momentum) * new_mean
                self.std = self.config.momentum * self.std + (1 - self.config.momentum) * new_std
            else:
                self.mean = new_mean
                self.std = new_std
            
            # Clamp std to avoid collapse
            self.std = torch.clamp(self.std, min=0.01)
        
        # Get best action sequence
        best_idx = elite_indices[0]
        best_action = action_sequences[best_idx, 0].cpu().numpy()
        
        # Store for analysis
        self.last_candidates = action_sequences.cpu().numpy()
        self.last_returns = returns.cpu().numpy()
        self.last_uncertainties = rollout.disagreements.mean(dim=1).cpu().numpy()
        
        # Compile info
        info = {
            "predicted_return": returns[best_idx].item(),
            "mean_uncertainty": rollout.disagreements[best_idx].mean().item(),
            "elite_return_mean": returns[elite_indices].mean().item(),
            "elite_return_std": returns[elite_indices].std().item(),
        }
        
        return best_action, info
    
    def get_candidate_statistics(self) -> dict:
        """Get statistics about last planning step's candidates."""
        if self.last_returns is None:
            return {}
        
        return {
            "returns_mean": self.last_returns.mean(),
            "returns_std": self.last_returns.std(),
            "returns_max": self.last_returns.max(),
            "returns_min": self.last_returns.min(),
            "uncertainty_mean": self.last_uncertainties.mean(),
            "uncertainty_std": self.last_uncertainties.std(),
        }


def run_mpc_episode(
    env,
    ensemble: DynamicsEnsemble,
    reward_head: Optional[RewardHead] = None,
    config: Optional[CEMConfig] = None,
    max_steps: int = 1000,
    render: bool = False,
) -> Tuple[float, list]:
    """
    Run a single episode with CEM-MPC control.
    
    Args:
        env: Gymnasium environment.
        ensemble: Trained dynamics ensemble.
        reward_head: Optional reward head.
        config: CEM configuration.
        max_steps: Maximum episode steps.
        render: Whether to render (ignored if env has no render mode).
    
    Returns:
        Tuple of (episode_return, step_info_list).
    """
    planner = CEMMPC(ensemble, reward_head, config)
    
    obs, _ = env.reset()
    episode_return = 0.0
    step_infos = []
    
    for step in range(max_steps):
        # Plan action
        action, info = planner.plan(obs, warm_start=(step > 0))
        
        # Execute in environment
        next_obs, reward, terminated, truncated, _ = env.step(action)
        
        episode_return += reward
        
        # Store step info
        step_info = {
            "step": step,
            "reward": reward,
            "predicted_return": info["predicted_return"],
            "uncertainty": info["mean_uncertainty"],
        }
        step_infos.append(step_info)
        
        if terminated or truncated:
            break
        
        obs = next_obs
    
    return episode_return, step_infos
