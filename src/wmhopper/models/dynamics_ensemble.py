"""
Probabilistic ensemble dynamics model.

Implements an ensemble of neural networks, each predicting a Gaussian distribution
over state deltas: p(Δs | s, a) = N(μ_θ(s,a), diag(σ²_θ(s,a))).
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from wmhopper.models.normalizer import InputNormalizer


class GaussianMLP(nn.Module):
    """
    MLP that outputs Gaussian parameters (mean and log variance).
    
    Architecture: input -> hidden layers -> (mean, logvar)
    Log variance is clamped to [min_logvar, max_logvar] for stability.
    """
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dims: List[int] = [512, 512],
        min_logvar: float = -10.0,
        max_logvar: float = 2.0,
        activation: str = "relu"
    ):
        """
        Initialize the Gaussian MLP.
        
        Args:
            input_dim: Input dimension (obs_dim + act_dim).
            output_dim: Output dimension (obs_dim for state delta).
            hidden_dims: List of hidden layer dimensions.
            min_logvar: Minimum log variance for clamping.
            max_logvar: Maximum log variance for clamping.
            activation: Activation function ('relu', 'swish', 'tanh').
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.min_logvar = min_logvar
        self.max_logvar = max_logvar
        
        # Build hidden layers
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if activation == "relu":
                layers.append(nn.ReLU())
            elif activation == "swish":
                layers.append(nn.SiLU())
            elif activation == "tanh":
                layers.append(nn.Tanh())
            prev_dim = hidden_dim
        
        self.hidden = nn.Sequential(*layers)
        
        # Output heads: mean and log variance
        self.mean_head = nn.Linear(prev_dim, output_dim)
        self.logvar_head = nn.Linear(prev_dim, output_dim)
        
        # Initialize output layers
        nn.init.xavier_uniform_(self.mean_head.weight)
        nn.init.zeros_(self.mean_head.bias)
        nn.init.xavier_uniform_(self.logvar_head.weight)
        nn.init.zeros_(self.logvar_head.bias)
    
    def forward(
        self,
        x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch, input_dim).
        
        Returns:
            Tuple of (mean, logvar), each of shape (batch, output_dim).
        """
        h = self.hidden(x)
        mean = self.mean_head(h)
        logvar = self.logvar_head(h)
        
        # Clamp log variance for stability
        logvar = torch.clamp(logvar, self.min_logvar, self.max_logvar)
        
        return mean, logvar
    
    def sample(
        self,
        x: torch.Tensor,
        deterministic: bool = False
    ) -> torch.Tensor:
        """
        Sample from the predicted Gaussian.
        
        Args:
            x: Input tensor.
            deterministic: If True, return mean instead of sampling.
        
        Returns:
            Sampled output of shape (batch, output_dim).
        """
        mean, logvar = self.forward(x)
        
        if deterministic:
            return mean
        
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mean + eps * std


class DynamicsEnsemble(nn.Module):
    """
    Ensemble of probabilistic dynamics models.
    
    Each member predicts p(Δs | s, a) as a Gaussian distribution.
    The ensemble provides epistemic uncertainty through member disagreement.
    
    Key methods:
        - predict(): Get mean and variance from all ensemble members
        - sample(): Sample a next state from the ensemble
        - compute_disagreement(): Compute epistemic uncertainty proxy
    
    Attributes:
        ensemble_size: Number of ensemble members.
        obs_dim: Observation dimension.
        act_dim: Action dimension.
    """
    
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        ensemble_size: int = 5,
        hidden_dims: List[int] = [512, 512],
        min_logvar: float = -10.0,
        max_logvar: float = 2.0,
        activation: str = "relu",
        normalize_inputs: bool = True,
    ):
        """
        Initialize the dynamics ensemble.
        
        Args:
            obs_dim: Observation dimension.
            act_dim: Action dimension.
            ensemble_size: Number of ensemble members (default 5).
            hidden_dims: Hidden layer dimensions for each member.
            min_logvar: Minimum log variance.
            max_logvar: Maximum log variance.
            activation: Activation function.
            normalize_inputs: Whether to normalize inputs.
        """
        super().__init__()
        
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.ensemble_size = ensemble_size
        self.normalize_inputs = normalize_inputs
        
        # Create ensemble members
        input_dim = obs_dim + act_dim
        self.members = nn.ModuleList([
            GaussianMLP(
                input_dim=input_dim,
                output_dim=obs_dim,  # Predict delta s
                hidden_dims=hidden_dims,
                min_logvar=min_logvar,
                max_logvar=max_logvar,
                activation=activation,
            )
            for _ in range(ensemble_size)
        ])
        
        # Input normalizer
        if normalize_inputs:
            self.normalizer = InputNormalizer(obs_dim, act_dim)
        else:
            self.normalizer = None
    
    def to(self, device: torch.device) -> "DynamicsEnsemble":
        """Move ensemble and normalizer to device."""
        result = super().to(device)
        if self.normalizer is not None:
            self.normalizer = self.normalizer.to(device)
        return result
    
    def _prepare_input(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        normalize: bool = True
    ) -> torch.Tensor:
        """Prepare normalized input for ensemble members."""
        if normalize and self.normalizer is not None:
            obs = self.normalizer.normalize_obs(obs)
            actions = self.normalizer.normalize_actions(actions)
        return torch.cat([obs, actions], dim=-1)
    
    def predict(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        member_idx: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict Gaussian parameters for state delta.
        
        Args:
            obs: Observations of shape (batch, obs_dim).
            actions: Actions of shape (batch, act_dim).
            member_idx: Optional specific member to use. If None, uses all.
        
        Returns:
            Tuple of (means, logvars).
            If member_idx is None: shapes (ensemble, batch, obs_dim)
            If member_idx is int: shapes (batch, obs_dim)
        """
        x = self._prepare_input(obs, actions)
        
        if member_idx is not None:
            return self.members[member_idx](x)
        
        means = []
        logvars = []
        for member in self.members:
            mean, logvar = member(x)
            means.append(mean)
            logvars.append(logvar)
        
        return torch.stack(means), torch.stack(logvars)
    
    def predict_next_obs(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        deterministic: bool = False,
        member_idx: Optional[int] = None
    ) -> torch.Tensor:
        """
        Predict next observation (current obs + predicted delta).
        
        Args:
            obs: Current observations.
            actions: Actions to take.
            deterministic: If True, use mean prediction.
            member_idx: Specific member to use, or None for random selection.
        
        Returns:
            Predicted next observations.
        """
        if member_idx is None:
            # Randomly select a member for each sample in batch
            member_idx = np.random.randint(0, self.ensemble_size)
        
        x = self._prepare_input(obs, actions)
        delta = self.members[member_idx].sample(x, deterministic=deterministic)
        
        return obs + delta
    
    def compute_disagreement(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute ensemble disagreement as epistemic uncertainty proxy.
        
        Disagreement = mean over ensemble of ||μ_e(s,a) - μ̄(s,a)||²
        averaged over state dimensions.
        
        Args:
            obs: Observations of shape (batch, obs_dim).
            actions: Actions of shape (batch, act_dim).
        
        Returns:
            Disagreement of shape (batch,).
        """
        means, _ = self.predict(obs, actions)  # (ensemble, batch, obs_dim)
        
        # Mean prediction across ensemble
        mean_prediction = means.mean(dim=0)  # (batch, obs_dim)
        
        # Compute squared difference from mean for each member
        squared_diff = (means - mean_prediction.unsqueeze(0)) ** 2  # (ensemble, batch, obs_dim)
        
        # Average over ensemble and state dimensions
        disagreement = squared_diff.mean(dim=(0, 2))  # (batch,)
        
        return disagreement
    
    def compute_aleatoric_uncertainty(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute aleatoric uncertainty from predicted variances.
        
        Returns mean predicted variance across ensemble and dimensions.
        
        Args:
            obs: Observations.
            actions: Actions.
        
        Returns:
            Aleatoric uncertainty of shape (batch,).
        """
        _, logvars = self.predict(obs, actions)  # (ensemble, batch, obs_dim)
        variances = torch.exp(logvars)
        return variances.mean(dim=(0, 2))  # (batch,)
    
    def gaussian_nll_loss(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        delta_obs: torch.Tensor,
        member_idx: int
    ) -> torch.Tensor:
        """
        Compute Gaussian negative log-likelihood loss.
        
        L = mean over batch of sum_i [ ((Δs_i - μ_i)² * exp(-logvar_i)) + logvar_i ]
        
        This is the proper loss for training probabilistic dynamics models.
        
        Args:
            obs: Current observations.
            actions: Actions.
            delta_obs: True state deltas (next_obs - obs).
            member_idx: Which ensemble member to compute loss for.
        
        Returns:
            Scalar loss tensor.
        """
        mean, logvar = self.predict(obs, actions, member_idx=member_idx)
        
        # Gaussian NLL: 0.5 * (logvar + (target - mean)^2 / var)
        inv_var = torch.exp(-logvar)
        mse = (delta_obs - mean) ** 2
        
        # Sum over dimensions, mean over batch
        loss = torch.mean(torch.sum(mse * inv_var + logvar, dim=-1))
        
        return loss
    
    def update_normalizer(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor
    ) -> None:
        """Update input normalization statistics."""
        if self.normalizer is not None:
            self.normalizer.update(obs, actions)
    
    def save(self, path: Union[str, Path]) -> None:
        """
        Save ensemble checkpoint.
        
        Args:
            path: Path to save the checkpoint.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        state = {
            "ensemble_state_dict": self.state_dict(),
            "obs_dim": self.obs_dim,
            "act_dim": self.act_dim,
            "ensemble_size": self.ensemble_size,
        }
        
        if self.normalizer is not None:
            state["normalizer_state_dict"] = self.normalizer.state_dict()
        
        torch.save(state, path)
        print(f"Saved ensemble to {path}")
    
    @classmethod
    def load(cls, path: Union[str, Path], device: torch.device) -> "DynamicsEnsemble":
        """
        Load ensemble from checkpoint.
        
        Args:
            path: Path to the checkpoint.
            device: Device to load the model to.
        
        Returns:
            Loaded DynamicsEnsemble.
        """
        state = torch.load(path, map_location=device)
        
        ensemble = cls(
            obs_dim=state["obs_dim"],
            act_dim=state["act_dim"],
            ensemble_size=state["ensemble_size"],
        )
        ensemble.load_state_dict(state["ensemble_state_dict"])
        
        if "normalizer_state_dict" in state and ensemble.normalizer is not None:
            ensemble.normalizer.load_state_dict(state["normalizer_state_dict"])
        
        ensemble = ensemble.to(device)
        print(f"Loaded ensemble from {path}")
        return ensemble
