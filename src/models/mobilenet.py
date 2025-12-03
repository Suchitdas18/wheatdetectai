"""
MobileNetV3 architecture for wheat disease classification
Optimized for mobile deployment with TFLite support
"""
import torch
import torch.nn as nn
import torchvision.models as models
from typing import Optional


class MobileNetV3Classifier(nn.Module):
    """
    MobileNetV3-Large based classifier for wheat disease detection
    
    Args:
        num_classes: Number of disease classes
        pretrained: Load ImageNet pretrained weights
        dropout_rate: Dropout rate before final layer
        freeze_backbone: Freeze backbone weights during training
    """
    
    def __init__(
        self,
        num_classes: int = 8,
        pretrained: bool = True,
        dropout_rate: float = 0.3,
        freeze_backbone: bool = False
    ):
        super().__init__()
        
        self.num_classes = num_classes
        
        # Load pretrained MobileNetV3-Large
        if pretrained:
            weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2
            self.backbone = models.mobilenet_v3_large(weights=weights)
        else:
            self.backbone = models.mobilenet_v3_large(weights=None)
        
        # Freeze backbone if requested
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
        
        # Get the number of features from the last layer
        in_features = self.backbone.classifier[0].in_features
        
        # Replace classifier head
        self.backbone.classifier = nn.Sequential(
            nn.Linear(in_features, 1280),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=dropout_rate, inplace=True),
            nn.Linear(1280, 256),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=dropout_rate * 0.7, inplace=True),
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
        return self.backbone(x)
    
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features before the final classifier
        
        Args:
            x: Input tensor of shape (B, 3, H, W)
            
        Returns:
            Feature tensor of shape (B, 1280)
        """
        # Forward through backbone features
        x = self.backbone.features(x)
        x = self.backbone.avgpool(x)
        x = torch.flatten(x, 1)
        
        # First layer of classifier (feature extraction)
        x = self.backbone.classifier[0](x)  # Linear
        x = self.backbone.classifier[1](x)  # Hardswish
        
        return x
    
    def unfreeze_backbone(self, layers_to_unfreeze: Optional[int] = None):
        """
        Unfreeze backbone layers for fine-tuning
        
        Args:
            layers_to_unfreeze: Number of layers to unfreeze from the end.
                               If None, unfreezes all layers.
        """
        if layers_to_unfreeze is None:
            # Unfreeze all
            for param in self.backbone.parameters():
                param.requires_grad = True
        else:
            # Unfreeze last N feature layers
            feature_layers = list(self.backbone.features.children())
            for layer in feature_layers[-layers_to_unfreeze:]:
                for param in layer.parameters():
                    param.requires_grad = True


class MobileNetV3Small(nn.Module):
    """
    MobileNetV3-Small variant for even smaller model size
    Ideal for extremely resource-constrained devices
    """
    
    def __init__(
        self,
        num_classes: int = 8,
        pretrained: bool = True,
        dropout_rate: float = 0.2
    ):
        super().__init__()
        
        self.num_classes = num_classes
        
        # Load pretrained MobileNetV3-Small
        if pretrained:
            weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
            self.backbone = models.mobilenet_v3_small(weights=weights)
        else:
            self.backbone = models.mobilenet_v3_small(weights=None)
        
        # Get the number of features
        in_features = self.backbone.classifier[0].in_features
        
        # Replace classifier head
        self.backbone.classifier = nn.Sequential(
            nn.Linear(in_features, 1024),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=dropout_rate, inplace=True),
            nn.Linear(1024, num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


def create_mobilenet_v3(
    variant: str = 'large',
    num_classes: int = 8,
    pretrained: bool = True,
    **kwargs
) -> nn.Module:
    """
    Factory function to create MobileNetV3 models
    
    Args:
        variant: Model variant ('large' or 'small')
        num_classes: Number of output classes
        pretrained: Use ImageNet pretrained weights
        **kwargs: Additional arguments passed to model constructor
        
    Returns:
        MobileNetV3 model instance
    """
    if variant.lower() == 'large':
        return MobileNetV3Classifier(
            num_classes=num_classes,
            pretrained=pretrained,
            **kwargs
        )
    elif variant.lower() == 'small':
        return MobileNetV3Small(
            num_classes=num_classes,
            pretrained=pretrained,
            **kwargs
        )
    else:
        raise ValueError(f"Unknown variant: {variant}. Choose 'large' or 'small'.")


if __name__ == "__main__":
    # Test model creation
    model_large = create_mobilenet_v3(variant='large', num_classes=8)
    model_small = create_mobilenet_v3(variant='small', num_classes=8)
    
    # Test forward pass
    dummy_input = torch.randn(2, 3, 224, 224)
    
    output_large = model_large(dummy_input)
    output_small = model_small(dummy_input)
    
    print("MobileNetV3-Large:")
    print(f"  Parameters: {sum(p.numel() for p in model_large.parameters()):,}")
    print(f"  Output shape: {output_large.shape}")
    
    print("\nMobileNetV3-Small:")
    print(f"  Parameters: {sum(p.numel() for p in model_small.parameters()):,}")
    print(f"  Output shape: {output_small.shape}")
    
    # Test feature extraction
    features = model_large.extract_features(dummy_input)
    print(f"\nExtracted features shape: {features.shape}")
