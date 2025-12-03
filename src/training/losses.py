"""
Custom loss functions for wheat disease detection
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance
    
    Reference: Lin et al. "Focal Loss for Dense Object Detection"
    
    Args:
        alpha: Weighting factor for each class
        gamma: Focusing parameter (higher = more focus on hard examples)
        reduction: Reduction method ('mean', 'sum', 'none')
    """
    
    def __init__(
        self,
        alpha: Optional[torch.Tensor] = None,
        gamma: float = 2.0,
        reduction: str = 'mean'
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: Logits of shape (B, C)
            targets: Ground truth labels of shape (B,)
            
        Returns:
            Focal loss value
        """
        # Get probabilities
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        p_t = torch.exp(-ce_loss)
        
        # Focal term
        focal_term = (1 - p_t) ** self.gamma
        
        # Apply alpha weighting if provided
        if self.alpha is not None:
            if self.alpha.device != inputs.device:
                self.alpha = self.alpha.to(inputs.device)
            alpha_t = self.alpha[targets]
            focal_term = alpha_t * focal_term
        
        loss = focal_term * ce_loss
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class LabelSmoothingCrossEntropy(nn.Module):
    """
    Label Smoothing Cross Entropy Loss
    Helps prevent overconfidence and improve generalization
    
    Args:
        epsilon: Smoothing factor (typically 0.1)
        reduction: Reduction method
    """
    
    def __init__(self, epsilon: float = 0.1, reduction: str = 'mean'):
        super().__init__()
        self.epsilon = epsilon
        self.reduction = reduction
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: Logits of shape (B, C)
            targets: Ground truth labels of shape (B,)
        """
        num_classes = inputs.size(-1)
        log_probs = F.log_softmax(inputs, dim=-1)
        
        # Create smoothed targets
        targets_one_hot = F.one_hot(targets, num_classes).float()
        targets_smooth = (1 - self.epsilon) * targets_one_hot + \
                        self.epsilon / num_classes
        
        loss = (-targets_smooth * log_probs).sum(dim=-1)
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class ConfidencePenaltyLoss(nn.Module):
    """
    Confidence Penalty Loss to encourage model uncertainty on ambiguous samples
    Combines cross-entropy with entropy regularization
    
    Args:
        alpha: Weight for confidence penalty term
        reduction: Reduction method
    """
    
    def __init__(self, alpha: float = 0.1, reduction: str = 'mean'):
        super().__init__()
        self.alpha = alpha
        self.reduction = reduction
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: Logits of shape (B, C)
            targets: Ground truth labels of shape (B,)
        """
        # Standard cross-entropy
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        
        # Confidence penalty (negative entropy)
        probs = F.softmax(inputs, dim=-1)
        entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=-1)
        penalty = -entropy  # Negative because we want to maximize entropy
        
        loss = ce_loss + self.alpha * penalty
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class CombinedLoss(nn.Module):
    """
    Combination of Focal Loss and Label Smoothing
    Leverages benefits of both techniques
    
    Args:
        alpha: Class weights for focal loss
        gamma: Focal loss gamma parameter
        epsilon: Label smoothing factor
        focal_weight: Weight for focal loss component
        smooth_weight: Weight for smoothing component
    """
    
    def __init__(
        self,
        alpha: Optional[torch.Tensor] = None,
        gamma: float = 2.0,
        epsilon: float = 0.1,
        focal_weight: float = 0.7,
        smooth_weight: float = 0.3
    ):
        super().__init__()
        self.focal_loss = FocalLoss(alpha=alpha, gamma=gamma)
        self.smooth_loss = LabelSmoothingCrossEntropy(epsilon=epsilon)
        self.focal_weight = focal_weight
        self.smooth_weight = smooth_weight
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: Logits of shape (B, C)
            targets: Ground truth labels of shape (B,)
        """
        focal = self.focal_loss(inputs, targets)
        smooth = self.smooth_loss(inputs, targets)
        
        return self.focal_weight * focal + self.smooth_weight * smooth


def get_loss_function(
    loss_type: str = 'focal',
    class_weights: Optional[torch.Tensor] = None,
    **kwargs
) -> nn.Module:
    """
    Factory function to create loss functions
    
    Args:
        loss_type: Type of loss ('focal', 'ce', 'smooth', 'combined')
        class_weights: Class weights for handling imbalance
        **kwargs: Additional arguments for specific losses
        
    Returns:
        Loss function instance
    """
    if loss_type == 'focal':
        return FocalLoss(
            alpha=class_weights,
            gamma=kwargs.get('gamma', 2.0)
        )
    elif loss_type == 'ce':
        if class_weights is not None:
            return nn.CrossEntropyLoss(weight=class_weights)
        else:
            return nn.CrossEntropyLoss()
    elif loss_type == 'smooth':
        return LabelSmoothingCrossEntropy(
            epsilon=kwargs.get('epsilon', 0.1)
        )
    elif loss_type == 'combined':
        return CombinedLoss(
            alpha=class_weights,
            gamma=kwargs.get('gamma', 2.0),
            epsilon=kwargs.get('epsilon', 0.1),
            focal_weight=kwargs.get('focal_weight', 0.7),
            smooth_weight=kwargs.get('smooth_weight', 0.3)
        )
    elif loss_type == 'confidence_penalty':
        return ConfidencePenaltyLoss(
            alpha=kwargs.get('alpha', 0.1)
        )
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")


if __name__ == "__main__":
    # Test loss functions
    print("Testing loss functions...")
    
    # Dummy data
    batch_size = 8
    num_classes = 8
    
    logits = torch.randn(batch_size, num_classes)
    targets = torch.randint(0, num_classes, (batch_size,))
    
    # Class weights (simulating imbalance)
    class_weights = torch.tensor([1.0, 2.0, 1.5, 3.0, 1.2, 2.5, 1.8, 2.2])
    
    # Test each loss
    print("\n1. Focal Loss:")
    focal_loss = FocalLoss(alpha=class_weights, gamma=2.0)
    loss_val = focal_loss(logits, targets)
    print(f"   Loss value: {loss_val.item():.4f}")
    
    print("\n2. Label Smoothing Cross Entropy:")
    smooth_loss = LabelSmoothingCrossEntropy(epsilon=0.1)
    loss_val = smooth_loss(logits, targets)
    print(f"   Loss value: {loss_val.item():.4f}")
    
    print("\n3. Confidence Penalty Loss:")
    penalty_loss = ConfidencePenaltyLoss(alpha=0.1)
    loss_val = penalty_loss(logits, targets)
    print(f"   Loss value: {loss_val.item():.4f}")
    
    print("\n4. Combined Loss:")
    combined_loss = CombinedLoss(alpha=class_weights, gamma=2.0, epsilon=0.1)
    loss_val = combined_loss(logits, targets)
    print(f"   Loss value: {loss_val.item():.4f}")
    
    print("\n5. Standard Cross Entropy (baseline):")
    ce_loss = nn.CrossEntropyLoss(weight=class_weights)
    loss_val = ce_loss(logits, targets)
    print(f"   Loss value: {loss_val.item():.4f}")
    
    print("\nAll loss functions working correctly!")
