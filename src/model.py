import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from typing import Tuple, Optional, Dict
import math

class ChannelAttention(nn.Module):
    def __init__(self, in_channels: int, reduction_ratio: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction_ratio, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction_ratio, in_channels, bias=False)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        
        # Average pool features
        avg_out = self.fc(self.avg_pool(x).view(b, c))
        # Max pool features
        max_out = self.fc(self.max_pool(x).view(b, c))
        
        out = avg_out + max_out
        return torch.sigmoid(out).view(b, c, 1, 1)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size//2)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Average pool along channel axis
        avg_out = torch.mean(x, dim=1, keepdim=True)
        # Max pool along channel axis
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv(x)
        return torch.sigmoid(x)

class CBAM(nn.Module):
    def __init__(self, in_channels: int, reduction_ratio: int = 16, kernel_size: int = 7):
        super().__init__()
        self.channel_attention = ChannelAttention(in_channels, reduction_ratio)
        self.spatial_attention = SpatialAttention(kernel_size)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Apply channel attention
        x = x * self.channel_attention(x)
        # Apply spatial attention
        x = x * self.spatial_attention(x)
        return x

class PrototypeLearningLayer(nn.Module):
    def __init__(self, feature_dim: int, num_prototypes: int, num_classes: int):
        super().__init__()
        self.num_prototypes = num_prototypes
        self.num_classes = num_classes
        
        # Initialize prototypes
        self.prototypes = nn.Parameter(
            torch.randn(num_classes, num_prototypes, feature_dim)
        )
        
        # Initialize prototype class assignments
        self.class_assignments = nn.Parameter(
            torch.zeros(num_classes, num_prototypes),
            requires_grad=False
        )
        
    def compute_similarities(self, features: torch.Tensor) -> torch.Tensor:
        """Compute similarities between features and prototypes"""
        # features shape: (batch_size, feature_dim)
        # prototypes shape: (num_classes, num_prototypes, feature_dim)
        
        # Reshape features for broadcasting
        features = features.unsqueeze(1).unsqueeze(1)  # (batch_size, 1, 1, feature_dim)
        
        # Compute L2 distances
        distances = torch.sum(
            (features - self.prototypes.unsqueeze(0)) ** 2,
            dim=-1
        )  # (batch_size, num_classes, num_prototypes)
        
        # Convert distances to similarities
        similarities = -distances
        return similarities
    
    def forward(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            features: Tensor of shape (batch_size, feature_dim)
            
        Returns:
            tuple: (class_logits, prototype_similarities)
        """
        similarities = self.compute_similarities(features)
        
        # Get class logits by max-pooling over prototypes
        class_logits = similarities.max(dim=2)[0]  # (batch_size, num_classes)
        
        return class_logits, similarities

class EvidentialHead(nn.Module):
    def __init__(self, feature_dim: int, num_classes: int):
        super().__init__()
        self.num_classes = num_classes
        
        # Network to predict Dirichlet parameters (evidence)
        self.evidence_net = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(feature_dim // 2, num_classes)
        )
        
    def compute_uncertainty(self, evidence: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Compute uncertainty metrics from evidence values"""
        # Add small epsilon to evidence for numerical stability
        evidence = evidence + 1e-10
        
        # Compute alpha parameters (α = e + 1)
        alpha = evidence + 1.0
        
        # Compute strength (sum of alpha)
        strength = torch.sum(alpha, dim=1)
        
        # Compute probability
        prob = alpha / strength.unsqueeze(1)
        
        # Compute uncertainty
        uncertainty = self.num_classes / strength
        
        return {
            'evidence': evidence,
            'alpha': alpha,
            'probability': prob,
            'uncertainty': uncertainty
        }
        
    def forward(self, features: torch.Tensor) -> Dict[str, torch.Tensor]:
        # Predict evidence
        evidence = F.softplus(self.evidence_net(features))
        
        # Compute uncertainty metrics
        uncertainty_dict = self.compute_uncertainty(evidence)
        return uncertainty_dict

class LungDiseaseModel(nn.Module):
    def __init__(self, 
                 num_classes: int,
                 num_prototypes: int = 10,
                 pretrained: bool = True,
                 freeze_backbone: bool = False):
        super().__init__()
        
        # Load EfficientNet-B4 backbone
        self.backbone = timm.create_model(
            'efficientnet_b4',
            pretrained=pretrained,
            features_only=True,
            out_indices=(4,)  # Get features from stage 5
        )
        
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
        
        # Get number of channels from the backbone's last feature map dynamically
        try:
            # timm feature_info API
            self.feature_channels = self.backbone.feature_info.channels()[-1]
        except Exception:
            # Fallback: run a tiny dummy tensor once
            with torch.no_grad():
                dummy = torch.zeros(1, 3, 224, 224)
                feat = self.backbone(dummy)[0]
                self.feature_channels = feat.shape[1]
        
        # Add CBAM attention
        self.cbam = CBAM(self.feature_channels)
        
        # Global Average Pooling
        self.gap = nn.AdaptiveAvgPool2d(1)
        
        # Feature dimension reduction (optional)
        self.feature_reduction = nn.Sequential(
            nn.Linear(self.feature_channels, self.feature_channels),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
        # Prototype learning layer
        self.prototype_layer = PrototypeLearningLayer(
            feature_dim=self.feature_channels,
            num_prototypes=num_prototypes,
            num_classes=num_classes
        )
        
        # Evidential head
        self.evidential_head = EvidentialHead(
            feature_dim=self.feature_channels,
            num_classes=num_classes
        )
        
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features from the backbone"""
        features = self.backbone(x)[0]  # Get stage 5 features
        return features
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        # Get backbone features
        features = self.get_features(x)
        
        # Apply CBAM attention
        attended_features = self.cbam(features)
        
        # Global average pooling
        pooled_features = self.gap(attended_features).squeeze(-1).squeeze(-1)
        
        # Optional feature reduction
        reduced_features = self.feature_reduction(pooled_features)
        
        # Get prototype-based logits and similarities
        class_logits, prototype_similarities = self.prototype_layer(reduced_features)
        
        # Get uncertainty estimates
        uncertainty_dict = self.evidential_head(reduced_features)
        
        # Combine all outputs
        output_dict = {
            'logits': class_logits,
            'prototype_similarities': prototype_similarities,
            'attended_features': attended_features,
            **uncertainty_dict
        }
        
        return output_dict

def create_model(
    num_classes: int,
    num_prototypes: int = 10,
    pretrained: bool = True
) -> LungDiseaseModel:
    """Factory function to create the lung disease model"""
    model = LungDiseaseModel(
        num_classes=num_classes,
        num_prototypes=num_prototypes,
        pretrained=pretrained
    )
    return model

if __name__ == "__main__":
    # Example usage
    model = create_model(num_classes=5, num_prototypes=10)
    
    # Test forward pass
    x = torch.randn(2, 3, 224, 224)
    outputs = model(x)
    
    print(f"Input shape: {x.shape}")
    print("\nOutput shapes:")
    for key, value in outputs.items():
        if isinstance(value, torch.Tensor):
            print(f"{key}: {value.shape}")