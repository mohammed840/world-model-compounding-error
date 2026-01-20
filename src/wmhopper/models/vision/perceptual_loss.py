"""
Perceptual loss using VGG features for improved image reconstruction.

Uses pretrained VGG16 to compare feature representations instead of raw pixels.
This produces sharper, more realistic reconstructions.
"""

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

# SSL workaround for macOS
import ssl
ssl._create_default_https_context = ssl._create_unverified_context


class VGGPerceptualLoss(nn.Module):
    """
    Perceptual loss using VGG16 features.
    
    Compares images in feature space rather than pixel space,
    producing perceptually better reconstructions.
    
    Attributes:
        layers: VGG layers to extract features from.
        weights: Weight for each layer's contribution to loss.
    """
    
    def __init__(
        self,
        layers: Optional[List[int]] = None,
        weights: Optional[List[float]] = None,
        resize: bool = True,
    ):
        """
        Initialize VGG perceptual loss.
        
        Args:
            layers: VGG layer indices to use (default: [3, 8, 15, 22]).
            weights: Weight for each layer (default: equal weights).
            resize: Whether to resize images to VGG input size.
        """
        super().__init__()
        
        # Default layers: relu1_2, relu2_2, relu3_3, relu4_3
        if layers is None:
            layers = [3, 8, 15, 22]
        self.layers = layers
        
        # Default equal weights
        if weights is None:
            weights = [1.0] * len(layers)
        self.weights = weights
        
        self.resize = resize
        
        # Load pretrained VGG16
        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        
        # Extract feature layers
        self.features = nn.ModuleList()
        prev_layer = 0
        for layer_idx in layers:
            self.features.append(
                nn.Sequential(*list(vgg.features.children())[prev_layer:layer_idx+1])
            )
            prev_layer = layer_idx + 1
        
        # Freeze VGG weights
        for param in self.parameters():
            param.requires_grad = False
        
        # VGG normalization (ImageNet stats)
        self.register_buffer(
            'mean',
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            'std',
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )
    
    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize input to VGG expected range."""
        # Ensure input is in [0, 1]
        if x.max() > 1.0:
            x = x / 255.0
        
        # Apply ImageNet normalization
        return (x - self.mean.to(x.device)) / self.std.to(x.device)
    
    def extract_features(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Extract VGG features from input."""
        # Resize if needed (VGG expects at least 32x32)
        if self.resize and (x.shape[2] < 32 or x.shape[3] < 32):
            x = F.interpolate(x, size=(64, 64), mode='bilinear', align_corners=False)
        
        # Normalize
        x = self.normalize(x)
        
        # Extract features
        features = []
        for layer in self.features:
            x = layer(x)
            features.append(x)
        
        return features
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute perceptual loss between predicted and target images.
        
        Args:
            pred: Predicted images (B, C, H, W) in [0, 1].
            target: Target images (B, C, H, W) in [0, 1].
        
        Returns:
            Perceptual loss scalar.
        """
        # Handle HWC format
        if pred.dim() == 4 and pred.shape[-1] == 3:
            pred = pred.permute(0, 3, 1, 2)
            target = target.permute(0, 3, 1, 2)
        
        # Extract features
        pred_features = self.extract_features(pred)
        with torch.no_grad():
            target_features = self.extract_features(target)
        
        # Compute weighted MSE in feature space
        loss = 0.0
        for i, (pf, tf, w) in enumerate(zip(pred_features, target_features, self.weights)):
            loss = loss + w * F.mse_loss(pf, tf)
        
        return loss


class CombinedReconstructionLoss(nn.Module):
    """
    Combined pixel + perceptual loss for image reconstruction.
    
    Attributes:
        pixel_weight: Weight for MSE pixel loss.
        perceptual_weight: Weight for VGG perceptual loss.
    """
    
    def __init__(
        self,
        pixel_weight: float = 1.0,
        perceptual_weight: float = 0.1,
    ):
        """
        Initialize combined loss.
        
        Args:
            pixel_weight: Weight for pixel-wise MSE.
            perceptual_weight: Weight for perceptual loss.
        """
        super().__init__()
        
        self.pixel_weight = pixel_weight
        self.perceptual_weight = perceptual_weight
        
        self.mse = nn.MSELoss()
        self.perceptual = VGGPerceptualLoss()
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> tuple:
        """
        Compute combined reconstruction loss.
        
        Args:
            pred: Predicted images.
            target: Target images.
        
        Returns:
            Tuple of (total_loss, pixel_loss, perceptual_loss).
        """
        # Pixel loss
        pixel_loss = self.mse(pred, target)
        
        # Perceptual loss
        perceptual_loss = self.perceptual(pred, target)
        
        # Combined
        total_loss = (
            self.pixel_weight * pixel_loss + 
            self.perceptual_weight * perceptual_loss
        )
        
        return total_loss, pixel_loss, perceptual_loss
