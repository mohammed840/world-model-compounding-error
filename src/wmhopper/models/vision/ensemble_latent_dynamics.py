"""
Ensemble of latent dynamics models for uncertainty estimation.

Uses disagreement between ensemble members as epistemic uncertainty.
"""

from typing import List, Tuple, Optional

import torch
import torch.nn as nn

from wmhopper.models.vision.latent_dynamics import LatentDynamics


class EnsembleLatentDynamics(nn.Module):
    """
    Ensemble of latent dynamics models.
    
    Provides uncertainty estimation via ensemble disagreement.
    
    Attributes:
        ensemble_size: Number of ensemble members.
        latent_dim: Latent space dimension.
        lowdim_dim: Low-dim observation dimension.
        action_dim: Action dimension.
    """
    
    def __init__(
        self,
        ensemble_size: int = 3,
        latent_dim: int = 64,
        lowdim_dim: int = 10,
        action_dim: int = 7,
        hidden_dim: int = 256,
    ):
        """
        Initialize the ensemble.
        
        Args:
            ensemble_size: Number of ensemble members.
            latent_dim: Latent space dimension.
            lowdim_dim: Low-dim observation dimension.
            action_dim: Action dimension.
            hidden_dim: Hidden layer dimension.
        """
        super().__init__()
        
        self.ensemble_size = ensemble_size
        self.latent_dim = latent_dim
        self.lowdim_dim = lowdim_dim
        self.action_dim = action_dim
        
        # Create ensemble members
        self.members = nn.ModuleList([
            LatentDynamics(
                latent_dim=latent_dim,
                lowdim_dim=lowdim_dim,
                action_dim=action_dim,
                hidden_dim=hidden_dim,
            )
            for _ in range(ensemble_size)
        ])
    
    def forward(
        self,
        z: torch.Tensor,
        x: torch.Tensor,
        action: torch.Tensor,
        member_idx: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Predict next state distribution.
        
        Args:
            z: Latent state (B, latent_dim).
            x: Low-dim observation (B, lowdim_dim).
            action: Action (B, action_dim).
            member_idx: If specified, use only this member.
        
        Returns:
            Tuple of (delta_z_mean, delta_z_logvar, delta_x_mean, delta_x_logvar).
        """
        if member_idx is not None:
            return self.members[member_idx](z, x, action)
        
        # Average over ensemble
        all_dz_mean, all_dz_logvar = [], []
        all_dx_mean, all_dx_logvar = [], []
        
        for member in self.members:
            dz_mean, dz_logvar, dx_mean, dx_logvar = member(z, x, action)
            all_dz_mean.append(dz_mean)
            all_dz_logvar.append(dz_logvar)
            all_dx_mean.append(dx_mean)
            all_dx_logvar.append(dx_logvar)
        
        # Stack and average
        dz_mean = torch.stack(all_dz_mean, dim=0).mean(dim=0)
        dz_logvar = torch.stack(all_dz_logvar, dim=0).mean(dim=0)
        dx_mean = torch.stack(all_dx_mean, dim=0).mean(dim=0)
        dx_logvar = torch.stack(all_dx_logvar, dim=0).mean(dim=0)
        
        return dz_mean, dz_logvar, dx_mean, dx_logvar
    
    def predict_next(
        self,
        z: torch.Tensor,
        x: torch.Tensor,
        action: torch.Tensor,
        deterministic: bool = True,
        member_idx: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict next state.
        
        Args:
            z: Latent state (B, latent_dim).
            x: Low-dim observation (B, lowdim_dim).
            action: Action (B, action_dim).
            deterministic: If True, return mean.
            member_idx: If specified, use only this member.
        
        Returns:
            Tuple of (next_z, next_x).
        """
        if member_idx is not None:
            return self.members[member_idx].predict_next(
                z, x, action, deterministic=deterministic
            )
        
        # Average over ensemble
        all_next_z, all_next_x = [], []
        for member in self.members:
            next_z, next_x = member.predict_next(z, x, action, deterministic=True)
            all_next_z.append(next_z)
            all_next_x.append(next_x)
        
        next_z = torch.stack(all_next_z, dim=0).mean(dim=0)
        next_x = torch.stack(all_next_x, dim=0).mean(dim=0)
        
        return next_z, next_x
    
    def compute_loss(
        self,
        z: torch.Tensor,
        x: torch.Tensor,
        action: torch.Tensor,
        target_z: torch.Tensor,
        target_x: torch.Tensor,
        member_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute loss for a specific ensemble member.
        
        Args:
            z: Current latent (B, latent_dim).
            x: Current low-dim (B, lowdim_dim).
            action: Action (B, action_dim).
            target_z: Target latent (B, latent_dim).
            target_x: Target low-dim (B, lowdim_dim).
            member_idx: Which member to compute loss for.
        
        Returns:
            Tuple of (total_loss, z_loss, x_loss).
        """
        return self.members[member_idx].compute_loss(
            z, x, action, target_z, target_x
        )
    
    def compute_disagreement(
        self,
        z: torch.Tensor,
        x: torch.Tensor,
        action: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute ensemble disagreement (epistemic uncertainty).
        
        Args:
            z: Latent state (B, latent_dim).
            x: Low-dim observation (B, lowdim_dim).
            action: Action (B, action_dim).
        
        Returns:
            Tuple of (z_disagreement, x_disagreement) as scalar tensors.
        """
        all_next_z, all_next_x = [], []
        
        for member in self.members:
            next_z, next_x = member.predict_next(z, x, action, deterministic=True)
            all_next_z.append(next_z)
            all_next_x.append(next_x)
        
        # Stack: (E, B, dim)
        z_stack = torch.stack(all_next_z, dim=0)
        x_stack = torch.stack(all_next_x, dim=0)
        
        # Disagreement = mean variance across ensemble
        z_disagreement = z_stack.var(dim=0).mean()
        x_disagreement = x_stack.var(dim=0).mean()
        
        return z_disagreement, x_disagreement
    
    def rollout(
        self,
        z_init: torch.Tensor,
        x_init: torch.Tensor,
        actions: torch.Tensor,
        deterministic: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Roll out predictions for a sequence of actions.
        
        Args:
            z_init: Initial latent (B, latent_dim).
            x_init: Initial low-dim (B, lowdim_dim).
            actions: Action sequence (B, T, action_dim).
            deterministic: If True, use mean predictions.
        
        Returns:
            Tuple of:
            - z_traj: Latent trajectory (B, T+1, latent_dim)
            - x_traj: Low-dim trajectory (B, T+1, lowdim_dim)
            - z_disagreement: Total z disagreement
            - x_disagreement: Total x disagreement
        """
        B, T, _ = actions.shape
        
        z_traj = [z_init]
        x_traj = [x_init]
        z_disagree_sum = 0.0
        x_disagree_sum = 0.0
        
        z, x = z_init, x_init
        
        for t in range(T):
            action = actions[:, t]
            
            # Compute disagreement
            z_d, x_d = self.compute_disagreement(z, x, action)
            z_disagree_sum = z_disagree_sum + z_d
            x_disagree_sum = x_disagree_sum + x_d
            
            # Predict next state
            z, x = self.predict_next(z, x, action, deterministic=deterministic)
            
            z_traj.append(z)
            x_traj.append(x)
        
        z_traj = torch.stack(z_traj, dim=1)
        x_traj = torch.stack(x_traj, dim=1)
        
        return z_traj, x_traj, z_disagree_sum, x_disagree_sum
