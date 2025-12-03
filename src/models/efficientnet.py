"""
EfficientNet architecture for wheat disease classification
Optimized for server-side deployment with better accuracy
"""
import torch
import torch.nn as nn
import timm
from typing import Optional


class EfficientNetClassifier(nn.Module):
    """
    EfficientNet-B3 based classifier for wheat disease detection
    
    Args:
        num_classes: Number of disease classes
        model_name: EfficientNet variant (b0-b7)
        pretrained: Load ImageNet pretrained weights
        dropout_rate: Dropout rate before final layer
        drop_path_rate: Stochastic depth rate
        freeze_backbone: Freeze backbone weights during training
    """
    
    def __init__(
        self,
        num_classes: int = 8,
        model_name: str = 'efficientnet_b3',
        pretrained: bool = True,
        dropout_rate: float = 0.3,
        drop_path_rate: float = 0.2,
        freeze_backbone: bool = False
    ):
        super().__init__()
        
        self.num_classes = num_classes
        self.model_name = model_name
        
        # Create EfficientNet using TIMM
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,  # Remove classifier head
            drop_rate=dropout_rate,
            drop_path_rate=drop_path_rate
        )
        
        # Freeze backbone if requested
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
        
        # Get the number of features
        in_features = self.backbone.num_features
        
        # Custom classifier head
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate * 0.7),
            nn.Linear(256, num_classes)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor of shape (B, 3, H, W)
            
        Returns:
            Logits of shape (B, num_classes)
        """
        # Extract features
        features = self.backbone(x)
        
        # Classify
        output = self.classifier(features)
        
        return output
    
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features before the final classifier
        
        Args:
            x: Input tensor of shape (B, 3, H, W)
            
        Returns:
            Feature tensor
        """
        features = self.backbone(x)
        
        # Apply global pooling and first layers
        x = self.classifier[0](features)  # AdaptiveAvgPool2d
        x = self.classifier[1](x)          # Flatten
        x = self.classifier[2](x)          # Linear
        x = self.classifier[3](x)          # BatchNorm
        x = self.classifier[4](x)          # ReLU
        
        return x
    
    def unfreeze_backbone(self, layers_to_unfreeze: Optional[int] = None):
        """
        Unfreeze backbone layers for fine-tuning
        
        Args:
            layers_to_unfreeze: Number of blocks to unfreeze from the end.
                               If None, unfreezes all layers.
        """
        if layers_to_unfreeze is None:
            # Unfreeze all
            for param in self.backbone.parameters():
                param.requires_grad = True
        else:
            # EfficientNet has blocks - unfreeze last N blocks
            blocks = list(self.backbone.blocks)
            for block in blocks[-layers_to_unfreeze:]:
                for param in block.parameters():
                    param.requires_grad = True


class EfficientNetV2Classifier(nn.Module):
    """
    EfficientNetV2 variant with improved training speed and accuracy
    """
    
    def __init__(
        self,
        num_classes: int = 8,
        model_name: str = 'tf_efficientnetv2_s',
        pretrained: bool = True,
        dropout_rate: float = 0.3
    ):
        super().__init__()
        
        self.num_classes = num_classes
        
        # Create EfficientNetV2
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0
        )
        
        in_features = self.backbone.num_features
        
        # Classifier head
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        output = self.classifier(features)
        return output


def create_efficientnet(
    variant: str = 'b3',
    num_classes: int = 8,
    pretrained: bool = True,
    **kwargs
) -> nn.Module:
    """
    Factory function to create EfficientNet models
    
    Args:
        variant: Model variant (b0-b7, v2_s, v2_m, v2_l)
        num_classes: Number of output classes
        pretrained: Use ImageNet pretrained weights
        **kwargs: Additional arguments passed to model constructor
        
    Returns:
        EfficientNet model instance
    """
    if variant.startswith('v2'):
        # EfficientNetV2
        model_name_map = {
            'v2_s': 'tf_efficientnetv2_s',
            'v2_m': 'tf_efficientnetv2_m',
            'v2_l': 'tf_efficientnetv2_l'
        }
        model_name = model_name_map.get(variant, 'tf_efficientnetv2_s')
        return EfficientNetV2Classifier(
            num_classes=num_classes,
            model_name=model_name,
            pretrained=pretrained,
            **kwargs
        )
    else:
        # EfficientNetV1
        model_name = f'efficientnet_{variant}'
        return EfficientNetClassifier(
            num_classes=num_classes,
            model_name=model_name,
            pretrained=pretrained,
            **kwargs
        )


if __name__ == "__main__":
    # Test model creation
    print("Testing EfficientNet models...")
    
    # EfficientNet-B3
    model_b3 = create_efficientnet(variant='b3', num_classes=8)
    
    # EfficientNetV2-S
    model_v2 = create_efficientnet(variant='v2_s', num_classes=8)
    
    # Test forward pass
    dummy_input = torch.randn(2, 3, 224, 224)
    
    output_b3 = model_b3(dummy_input)
    output_v2 = model_v2(dummy_input)
    
    print("\nEfficientNet-B3:")
    print(f"  Parameters: {sum(p.numel() for p in model_b3.parameters()):,}")
    print(f"  Output shape: {output_b3.shape}")
    
    print("\nEfficientNetV2-S:")
    print(f"  Parameters: {sum(p.numel() for p in model_v2.parameters()):,}")
    print(f"  Output shape: {output_v2.shape}")
    
    # Test feature extraction
    features = model_b3.extract_features(dummy_input)
    print(f"\nExtracted features shape: {features.shape}")
    
    # List available EfficientNet variants
    print("\nAvailable variants:")
    print("  EfficientNetV1: b0, b1, b2, b3, b4, b5, b6, b7")
    print("  EfficientNetV2: v2_s, v2_m, v2_l")
