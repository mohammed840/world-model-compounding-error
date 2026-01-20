"""
CNN encoder for image observations.

Maps images to latent representations for world model learning.
"""

from typing import Tuple

import torch
import torch.nn as nn


class CNNEncoder(nn.Module):
    """
    Convolutional encoder for image observations.
    
    Architecture: 4-layer CNN with BatchNorm and ReLU.
    Input: (B, C, H, W) image tensor
    Output: (B, latent_dim) latent vector
    
    Attributes:
        latent_dim: Dimension of latent representation.
        input_channels: Number of input image channels.
    """
    
    def __init__(
        self,
        latent_dim: int = 64,
        input_channels: int = 3,
        input_size: Tuple[int, int] = (84, 84),
    ):
        """
        Initialize the encoder.
        
        Args:
            latent_dim: Output latent dimension.
            input_channels: Number of input channels (3 for RGB).
            input_size: Input image size (H, W).
        """
        super().__init__()
        
        self.latent_dim = latent_dim
        self.input_channels = input_channels
        self.input_size = input_size
        
        # Convolutional layers
        # Input: (B, 3, 84, 84)
        self.conv = nn.Sequential(
            # Layer 1: 84x84 -> 41x41
            nn.Conv2d(input_channels, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            # Layer 2: 41x41 -> 20x20
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            # Layer 3: 20x20 -> 9x9
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            # Layer 4: 9x9 -> 4x4
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        
        # Compute flat size after conv layers
        self._compute_flat_size()
        
        # FC layer to latent dim
        self.fc = nn.Sequential(
            nn.Linear(self.flat_size, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, latent_dim),
        )
        
        # Initialize weights
        self._init_weights()
    
    def _compute_flat_size(self) -> None:
        """Compute flattened size after conv layers."""
        with torch.no_grad():
            dummy = torch.zeros(1, self.input_channels, *self.input_size)
            out = self.conv(dummy)
            self.flat_size = out.numel()
            self.conv_out_shape = out.shape[1:]
    
    def _init_weights(self) -> None:
        """Initialize weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode image to latent.
        
        Args:
            x: Image tensor of shape (B, C, H, W) or (B, H, W, C).
               Values should be in [0, 1].
        
        Returns:
            Latent tensor of shape (B, latent_dim).
        """
        # Handle (B, H, W, C) format
        if x.dim() == 4 and x.shape[-1] == self.input_channels:
            x = x.permute(0, 3, 1, 2)
        
        # Ensure values are in [0, 1]
        if x.max() > 1.0:
            x = x / 255.0
        
        h = self.conv(x)
        h = h.reshape(h.size(0), -1)
        z = self.fc(h)
        return z
    
    def get_conv_features(self, x: torch.Tensor) -> torch.Tensor:
        """Get intermediate conv features (for visualization)."""
        if x.dim() == 4 and x.shape[-1] == self.input_channels:
            x = x.permute(0, 3, 1, 2)
        if x.max() > 1.0:
            x = x / 255.0
        return self.conv(x)
