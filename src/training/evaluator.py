"""
Evaluation metrics for wheat disease classification
"""
import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    average_precision_score
)
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
import seaborn as sns


class MetricsCalculator:
    """
    Calculate comprehensive classification metrics
    """
    
    def __init__(self, class_names: List[str]):
        self.class_names = class_names
        self.num_classes = len(class_names)
        
        # Storage for predictions and labels
        self.all_preds = []
        self.all_labels = []
        self.all_probs = []
    
    def update(
        self,
        predictions: torch.Tensor,
        labels: torch.Tensor,
        probabilities: Optional[torch.Tensor] = None
    ):
        """
        Update metrics with new batch
        
        Args:
            predictions: Predicted class indices (B,)
            labels: Ground truth labels (B,)
            probabilities: Class probabilities (B, C)
        """
        self.all_preds.extend(predictions.cpu().numpy())
        self.all_labels.extend(labels.cpu().numpy())
        
        if probabilities is not None:
            self.all_probs.extend(probabilities.cpu().numpy())
    
    def compute(self) -> Dict[str, float]:
        """
        Compute all metrics
        
        Returns:
            Dictionary of metric names and values
        """
        preds = np.array(self.all_preds)
        labels = np.array(self.all_labels)
        
        # Overall accuracy
        accuracy = accuracy_score(labels, preds)
        
        # Per-class metrics
        precision, recall, f1, support = precision_recall_fscore_support(
            labels, preds, average=None, zero_division=0
        )
        
        # Macro averages
        macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
            labels, preds, average='macro', zero_division=0
        )
        
        # Weighted averages (account for class imbalance)
        weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(
            labels, preds, average='weighted', zero_division=0
        )
        
        metrics = {
            'accuracy': accuracy,
            'macro_precision': macro_precision,
            'macro_recall': macro_recall,
            'macro_f1': macro_f1,
            'weighted_precision': weighted_precision,
            'weighted_recall': weighted_recall,
            'weighted_f1': weighted_f1,
        }
        
        # Per-class metrics
        for i, class_name in enumerate(self.class_names):
            metrics[f'{class_name}_precision'] = precision[i]
            metrics[f'{class_name}_recall'] = recall[i]
            metrics[f'{class_name}_f1'] = f1[i]
            metrics[f'{class_name}_support'] = support[i]
        
        # AUC-ROC if probabilities are available
        if len(self.all_probs) > 0:
            probs = np.array(self.all_probs)
            
            # Binarize labels for multi-class AUC
            from sklearn.preprocessing import label_binarize
            labels_bin = label_binarize(labels, classes=range(self.num_classes))
            
            # Macro-average AUC
            try:
                auc_macro = roc_auc_score(labels_bin, probs, average='macro', multi_class='ovr')
                metrics['auc_macro'] = auc_macro
            except ValueError:
                metrics['auc_macro'] = 0.0
            
            # Weighted-average AUC
            try:
                auc_weighted = roc_auc_score(labels_bin, probs, average='weighted', multi_class='ovr')
                metrics['auc_weighted'] = auc_weighted
            except ValueError:
                metrics['auc_weighted'] = 0.0
            
            # Per-class AUC
            for i, class_name in enumerate(self.class_names):
                try:
                    auc_class = roc_auc_score(labels_bin[:, i], probs[:, i])
                    metrics[f'{class_name}_auc'] = auc_class
                except ValueError:
                    metrics[f'{class_name}_auc'] = 0.0
        
        return metrics
    
    def get_confusion_matrix(self) -> np.ndarray:
        """
        Get confusion matrix
        
        Returns:
            Confusion matrix of shape (C, C)
        """
        preds = np.array(self.all_preds)
        labels = np.array(self.all_labels)
        return confusion_matrix(labels, preds)
    
    def plot_confusion_matrix(
        self,
        save_path: Optional[str] = None,
        normalize: bool = True
    ):
        """
        Plot confusion matrix
        
        Args:
            save_path: Path to save figure
            normalize: Normalize by true labels
        """
        cm = self.get_confusion_matrix()
        
        if normalize:
            cm = cm.astype('float') / (cm.sum(axis=1)[:, np.newaxis] + 1e-8)
            fmt = '.2f'
            title = 'Normalized Confusion Matrix'
        else:
            fmt = 'd'
            title = 'Confusion Matrix'
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            cm,
            annot=True,
            fmt=fmt,
            cmap='Blues',
            xticklabels=self.class_names,
            yticklabels=self.class_names,
            square=True,
            cbar_kws={'label': 'Proportion' if normalize else 'Count'}
        )
        plt.title(title)
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()
        
        plt.close()
    
    def print_classification_report(self):
        """Print detailed classification report"""
        preds = np.array(self.all_preds)
        labels = np.array(self.all_labels)
        
        report = classification_report(
            labels,
            preds,
            target_names=self.class_names,
            digits=4
        )
        print("\nClassification Report:")
        print("=" * 70)
        print(report)
    
    def reset(self):
        """Reset stored predictions and labels"""
        self.all_preds = []
        self.all_labels = []
        self.all_probs = []


def calculate_top_k_accuracy(
    outputs: torch.Tensor,
    targets: torch.Tensor,
    k: int = 3
) -> float:
    """
    Calculate top-k accuracy
    
    Args:
        outputs: Model logits (B, C)
        targets: Ground truth labels (B,)
        k: Top-k value
        
    Returns:
        Top-k accuracy
    """
    with torch.no_grad():
        batch_size = targets.size(0)
        _, pred = outputs.topk(k, dim=1, largest=True, sorted=True)
        pred = pred.t()
        correct = pred.eq(targets.view(1, -1).expand_as(pred))
        correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
        acc = correct_k.mul_(100.0 / batch_size)
    
    return acc.item()


def calculate_early_detection_metrics(
    predictions: np.ndarray,
    labels: np.ndarray,
    lesion_sizes: np.ndarray,
    small_threshold: float = 50.0  # pixels^2
) -> Dict[str, float]:
    """
    Calculate metrics specifically for early detection (small lesions)
    
    Args:
        predictions: Predicted labels
        labels: True labels
        lesion_sizes: Lesion area in pixels
        small_threshold: Threshold for "small" lesions
        
    Returns:
        Dictionary with early detection metrics
    """
    # Filter for small lesions
    small_mask = lesion_sizes < small_threshold
    
    if small_mask.sum() == 0:
        return {
            'early_detection_accuracy': 0.0,
            'early_detection_recall': 0.0,
            'small_lesion_count': 0
        }
    
    small_preds = predictions[small_mask]
    small_labels = labels[small_mask]
    
    accuracy = accuracy_score(small_labels, small_preds)
    _, recall, _, _ = precision_recall_fscore_support(
        small_labels, small_preds, average='macro', zero_division=0
    )
    
    return {
        'early_detection_accuracy': accuracy,
        'early_detection_recall': recall,
        'small_lesion_count': int(small_mask.sum())
    }


if __name__ == "__main__":
    # Test metrics calculator
    print("Testing Metrics Calculator...")
    
    # Dummy data
    class_names = [
        "Healthy", "Yellow Rust", "Brown Rust", "Stem Rust",
        "Powdery Mildew", "Septoria", "Fusarium", "Tan Spot"
    ]
    
    num_samples = 100
    num_classes = len(class_names)
    
    # Simulate predictions
    preds = torch.randint(0, num_classes, (num_samples,))
    labels = torch.randint(0, num_classes, (num_samples,))
    probs = torch.softmax(torch.randn(num_samples, num_classes), dim=1)
    
    # Calculate metrics
    calculator = MetricsCalculator(class_names)
    calculator.update(preds, labels, probs)
    
    metrics = calculator.compute()
    
    print("\nOverall Metrics:")
    print(f"  Accuracy: {metrics['accuracy']:.4f}")
    print(f"  Macro F1: {metrics['macro_f1']:.4f}")
    print(f"  Weighted F1: {metrics['weighted_f1']:.4f}")
    print(f"  AUC (Macro): {metrics['auc_macro']:.4f}")
    
    print("\nPer-Class F1 Scores:")
    for class_name in class_names:
        f1_key = f'{class_name}_f1'
        if f1_key in metrics:
            print(f"  {class_name}: {metrics[f1_key]:.4f}")
    
    # Print classification report
    calculator.print_classification_report()
    
    print("\nMetrics calculation complete!")
