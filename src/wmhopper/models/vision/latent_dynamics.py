"""
Probabilistic latent dynamics model.

Predicts Gaussian distributions over next latent state and low-dim state
given current state and action.
"""

from typing import Tuple, Optional

import torch
import torch.nn as nn


class LatentDynamics(nn.Module):
    """
    Probabilistic dynamics model in latent + low-dim space.
    
    Predicts:
    - Δz ~ N(μ_z, σ_z²): Change in latent state
    - Δx ~ N(μ_x, σ_x²): Change in low-dim state
    
    The model predicts deltas which are added to current states.
    
    Attributes:
        latent_dim: Dimension of latent space (z).
        lowdim_dim: Dimension of low-dim observation (x).
        action_dim: Dimension of action space.
        hidden_dim: Hidden layer size.
    """
    
    def __init__(
        self,
        latent_dim: int = 64,
        lowdim_dim: int = 10,
        action_dim: int = 7,
        hidden_dim: int = 256,
        min_logvar: float = -10.0,
        max_logvar: float = 2.0,
    ):
        """
        Initialize the dynamics model.
        
        Args:
            latent_dim: Latent space dimension.
            lowdim_dim: Low-dim observation dimension.
            action_dim: Action dimension.
            hidden_dim: Hidden layer dimension.
            min_logvar: Minimum log variance.
            max_logvar: Maximum log variance.
        """
        super().__init__()
        
        self.latent_dim = latent_dim
        self.lowdim_dim = lowdim_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.min_logvar = min_logvar
        self.max_logvar = max_logvar
        
        # Input: [z, x, a]
        input_dim = latent_dim + lowdim_dim + action_dim
        
        # Output: [Δz_mean, Δz_logvar, Δx_mean, Δx_logvar]
        output_dim = 2 * (latent_dim + lowdim_dim)
        
        # MLP
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, output_dim),
        )
        
        # Initialize output layer with small weights
        nn.init.zeros_(self.net[-1].bias)
        nn.init.xavier_uniform_(self.net[-1].weight, gain=0.01)
    
    def forward(
        self,
        z: torch.Tensor,
        x: torch.Tensor,
        action: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Predict next state distribution.
        
        Args:
            z: Latent state (B, latent_dim).
            x: Low-dim observation (B, lowdim_dim).
            action: Action (B, action_dim).
        
        Returns:
            Tuple of (delta_z_mean, delta_z_logvar, delta_x_mean, delta_x_logvar).
        """
        # Concatenate inputs
        inputs = torch.cat([z, x, action], dim=-1)
        
        # Forward through MLP
        out = self.net(inputs)
        
        # Split into means and logvars
        delta_z_mean = out[:, :self.latent_dim]
        delta_z_logvar = out[:, self.latent_dim:2*self.latent_dim]
        delta_x_mean = out[:, 2*self.latent_dim:2*self.latent_dim + self.lowdim_dim]
        delta_x_logvar = out[:, 2*self.latent_dim + self.lowdim_dim:]
        
        # Clamp logvar
        delta_z_logvar = torch.clamp(delta_z_logvar, self.min_logvar, self.max_logvar)
        delta_x_logvar = torch.clamp(delta_x_logvar, self.min_logvar, self.max_logvar)
        
        return delta_z_mean, delta_z_logvar, delta_x_mean, delta_x_logvar
    
    def predict_next(
        self,
        z: torch.Tensor,
        x: torch.Tensor,
        action: torch.Tensor,
        deterministic: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict next state (mean or sampled).
        
        Args:
            z: Latent state (B, latent_dim).
            x: Low-dim observation (B, lowdim_dim).
            action: Action (B, action_dim).
            deterministic: If True, return mean. If False, sample.
        
        Returns:
            Tuple of (next_z, next_x).
        """
        dz_mean, dz_logvar, dx_mean, dx_logvar = self.forward(z, x, action)
        
        if deterministic:
            next_z = z + dz_mean
            next_x = x + dx_mean
        else:
            dz_std = torch.exp(0.5 * dz_logvar)
            dx_std = torch.exp(0.5 * dx_logvar)
            
            next_z = z + dz_mean + dz_std * torch.randn_like(dz_mean)
            next_x = x + dx_mean + dx_std * torch.randn_like(dx_mean)
        
        return next_z, next_x
    
    def compute_loss(
        self,
        z: torch.Tensor,
        x: torch.Tensor,
        action: torch.Tensor,
        target_z: torch.Tensor,
        target_x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute Gaussian NLL loss.
        
        Args:
            z: Current latent (B, latent_dim).
            x: Current low-dim (B, lowdim_dim).
            action: Action (B, action_dim).
            target_z: Target latent (B, latent_dim).
            target_x: Target low-dim (B, lowdim_dim).
        
        Returns:
            Tuple of (total_loss, z_loss, x_loss).
        """
        dz_mean, dz_logvar, dx_mean, dx_logvar = self.forward(z, x, action)
        
        # Target deltas
        delta_z_target = target_z - z
        delta_x_target = target_x - x
        
        # Gaussian NLL: (y - μ)² / σ² + log(σ²)
        z_inv_var = torch.exp(-dz_logvar)
        z_loss = torch.mean(
            torch.sum((delta_z_target - dz_mean) ** 2 * z_inv_var + dz_logvar, dim=-1)
        )
        
        x_inv_var = torch.exp(-dx_logvar)
        x_loss = torch.mean(
            torch.sum((delta_x_target - dx_mean) ** 2 * x_inv_var + dx_logvar, dim=-1)
        )
        
        total_loss = z_loss + x_loss
        
        return total_loss, z_loss, x_loss
