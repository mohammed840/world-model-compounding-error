"""
CNN decoder for image reconstruction.

Maps latent representations back to images.
"""

from typing import Tuple

import torch
import torch.nn as nn


class CNNDecoder(nn.Module):
    """
    Convolutional decoder for image reconstruction.
    
    Architecture: 4-layer transposed CNN with BatchNorm and ReLU.
    Input: (B, latent_dim) latent vector
    Output: (B, C, H, W) reconstructed image
    
    Attributes:
        latent_dim: Dimension of latent representation.
        output_channels: Number of output image channels.
    """
    
    def __init__(
        self,
        latent_dim: int = 64,
        output_channels: int = 3,
        output_size: Tuple[int, int] = (84, 84),
    ):
        """
        Initialize the decoder.
        
        Args:
            latent_dim: Input latent dimension.
            output_channels: Number of output channels (3 for RGB).
            output_size: Output image size (H, W).
        """
        super().__init__()
        
        self.latent_dim = latent_dim
        self.output_channels = output_channels
        self.output_size = output_size
        
        # FC layer from latent to conv input
        # Target: 4x4 with 256 channels
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 256 * 4 * 4),
            nn.ReLU(inplace=True),
        )
        
        # Transposed convolutional layers
        # 4x4 -> 84x84
        self.deconv = nn.Sequential(
            # Layer 1: 4x4 -> 9x9
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            # Layer 2: 9x9 -> 20x20
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            # Layer 3: 20x20 -> 41x41
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1, output_padding=0),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            # Layer 4: 41x41 -> 84x84
            nn.ConvTranspose2d(32, output_channels, kernel_size=4, stride=2, padding=1, output_padding=0),
            nn.Sigmoid(),  # Output in [0, 1]
        )
        
        # Final resize to ensure exact output size
        self.resize = nn.Upsample(size=output_size, mode='bilinear', align_corners=False)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self) -> None:
        """Initialize weights."""
        for m in self.modules():
            if isinstance(m, nn.ConvTranspose2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Decode latent to image.
        
        Args:
            z: Latent tensor of shape (B, latent_dim).
        
        Returns:
            Image tensor of shape (B, C, H, W) with values in [0, 1].
        """
        h = self.fc(z)
        h = h.reshape(h.size(0), 256, 4, 4)
        x = self.deconv(h)
        x = self.resize(x)
        return x
    
    def forward_hwc(self, z: torch.Tensor) -> torch.Tensor:
        """
        Decode latent to image in (B, H, W, C) format.
        
        Args:
            z: Latent tensor of shape (B, latent_dim).
        
        Returns:
            Image tensor of shape (B, H, W, C) with values in [0, 1].
        """
        x = self.forward(z)
        return x.permute(0, 2, 3, 1)
