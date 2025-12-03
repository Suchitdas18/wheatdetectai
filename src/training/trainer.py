"""
Training loop for wheat disease classification models
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler
from pathlib import Path
from typing import Optional, Dict, Callable
from tqdm import tqdm
import time
import json

from .evaluator import MetricsCalculator, calculate_top_k_accuracy
from .losses import get_loss_function
from ..utils.logger import setup_logger


class Trainer:
    """
    Training manager for wheat disease classification
    
    Args:
        model: PyTorch model to train
        train_loader: Training data loader
        val_loader: Validation data loader
        criterion: Loss function
        optimizer: PyTorch optimizer
        scheduler: Learning rate scheduler
        device: Device to train on ('cuda' or 'cpu')
        class_names: List of class names for metrics
        save_dir: Directory to save checkpoints
        logger: Logger instance
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        optimizer: Optimizer,
        scheduler: Optional[_LRScheduler] = None,
        device: str = 'cuda',
        class_names: list = None,
        save_dir: Path = Path('models/checkpoints'),
        logger = None
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        
        self.class_names = class_names or [f"Class_{i}" for i in range(8)]
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger = logger or setup_logger('trainer')
        
        # Training state
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.best_val_acc = 0.0
        self.epochs_without_improvement = 0
        
        # History
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'learning_rate': []
        }
    
    def train_epoch(self) -> Dict[str, float]:
        """
        Train for one epoch
        
        Returns:
            Dictionary of training metrics
        """
        self.model.train()
        
        running_loss = 0.0
        metrics_calc = MetricsCalculator(self.class_names)
        
        progress_bar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch}")
        
        for batch_idx, (images, labels) in enumerate(progress_bar):
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            # Update metrics
            running_loss += loss.item()
            
            probabilities = torch.softmax(outputs, dim=1)
            predictions = torch.argmax(probabilities, dim=1)
            
            metrics_calc.update(predictions, labels, probabilities)
            
            # Update progress bar
            progress_bar.set_postfix({
                'loss': loss.item(),
                'lr': self.optimizer.param_groups[0]['lr']
            })
        
        # Compute epoch metrics
        epoch_loss = running_loss / len(self.train_loader)
        metrics = metrics_calc.compute()
        
        return {
            'loss': epoch_loss,
            'accuracy': metrics['accuracy'],
            'f1_macro': metrics['macro_f1']
        }
    
    def validate(self) -> Dict[str, float]:
        """
        Validate the model
        
        Returns:
            Dictionary of validation metrics
        """
        self.model.eval()
        
        running_loss = 0.0
        metrics_calc = MetricsCalculator(self.class_names)
        
        with torch.no_grad():
            for images, labels in tqdm(self.val_loader, desc="Validation"):
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # Forward pass
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                # Update metrics
                running_loss += loss.item()
                
                probabilities = torch.softmax(outputs, dim=1)
                predictions = torch.argmax(probabilities, dim=1)
                
                metrics_calc.update(predictions, labels, probabilities)
        
        # Compute metrics
        epoch_loss = running_loss / len(self.val_loader)
        metrics = metrics_calc.compute()
        
        return {
            'loss': epoch_loss,
            'accuracy': metrics['accuracy'],
            'f1_macro': metrics['macro_f1'],
            'f1_weighted': metrics['weighted_f1'],
            'auc_macro': metrics.get('auc_macro', 0.0)
        }
    
    def train(
        self,
        epochs: int,
        early_stopping_patience: int = 10,
        save_best_only: bool = True,
        verbose: bool = True
    ):
        """
        Train the model for multiple epochs
        
        Args:
            epochs: Number of epochs to train
            early_stopping_patience: Patience for early stopping
            save_best_only: Only save the best model
            verbose: Print detailed training information
        """
        self.logger.info(f"Starting training for {epochs} epochs")
        self.logger.info(f"Device: {self.device}")
        self.logger.info(f"Training samples: {len(self.train_loader.dataset)}")
        self.logger.info(f"Validation samples: {len(self.val_loader.dataset)}")
        
        for epoch in range(epochs):
            self.current_epoch = epoch + 1
            
            # Training phase
            train_metrics = self.train_epoch()
            
            # Validation phase
            val_metrics = self.validate()
            
            # Update learning rate scheduler
            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics['loss'])
                else:
                    self.scheduler.step()
            
            # Store history
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['train_acc'].append(train_metrics['accuracy'])
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['val_acc'].append(val_metrics['accuracy'])
            self.history['learning_rate'].append(self.optimizer.param_groups[0]['lr'])
            
            # Log metrics
            if verbose:
                self.logger.info(
                    f"Epoch {self.current_epoch}/{epochs} - "
                    f"Train Loss: {train_metrics['loss']:.4f}, "
                    f"Train Acc: {train_metrics['accuracy']:.4f}, "
                    f"Val Loss: {val_metrics['loss']:.4f}, "
                    f"Val Acc: {val_metrics['accuracy']:.4f}, "
                    f"Val F1: {val_metrics['f1_macro']:.4f}, "
                    f"LR: {self.optimizer.param_groups[0]['lr']:.6f}"
                )
            
            # Save checkpoint
            improved = False
            
            # Check for improvement (based on validation loss)
            if val_metrics['loss'] < self.best_val_loss:
                self.best_val_loss = val_metrics['loss']
                improved = True
            
            # Also track best accuracy
            if val_metrics['accuracy'] > self.best_val_acc:
                self.best_val_acc = val_metrics['accuracy']
                improved = True
            
            if improved:
                self.epochs_without_improvement = 0
                if save_best_only or not save_best_only:
                    self.save_checkpoint(
                        filename=f'best_model_epoch_{self.current_epoch}.pth',
                        is_best=True
                    )
                    self.logger.info(f"✓ Saved best model (Val Acc: {val_metrics['accuracy']:.4f})")
            else:
                self.epochs_without_improvement += 1
                
                # Save periodic checkpoint
                if not save_best_only and self.current_epoch % 10 == 0:
                    self.save_checkpoint(
                        filename=f'checkpoint_epoch_{self.current_epoch}.pth'
                    )
            
            # Early stopping
            if self.epochs_without_improvement >= early_stopping_patience:
                self.logger.info(
                    f"Early stopping triggered after {self.current_epoch} epochs "
                    f"(no improvement for {early_stopping_patience} epochs)"
                )
                break
        
        # Save final model
        self.save_checkpoint(filename='final_model.pth')
        
        # Save training history
        self.save_history()
        
        self.logger.info("Training completed!")
        self.logger.info(f"Best validation loss: {self.best_val_loss:.4f}")
        self.logger.info(f"Best validation accuracy: {self.best_val_acc:.4f}")
    
    def save_checkpoint(self, filename: str = 'checkpoint.pth', is_best: bool = False):
        """
        Save model checkpoint
        
        Args:
            filename: Checkpoint filename
            is_best: Whether this is the best model so far
        """
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_loss': self.best_val_loss,
            'best_val_acc': self.best_val_acc,
            'history': self.history,
            'class_names': self.class_names
        }
        
        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        checkpoint_path = self.save_dir / filename
        torch.save(checkpoint, checkpoint_path)
        
        # Save as 'best.pth' if this is the best model
        if is_best:
            best_path = self.save_dir / 'best.pth'
            torch.save(checkpoint, best_path)
    
    def load_checkpoint(self, checkpoint_path: Path):
        """
        Load model checkpoint
        
        Args:
            checkpoint_path: Path to checkpoint file
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if 'scheduler_state_dict' in checkpoint and self.scheduler is not None:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.current_epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint['best_val_loss']
        self.best_val_acc = checkpoint['best_val_acc']
        self.history = checkpoint['history']
        
        self.logger.info(f"Loaded checkpoint from epoch {self.current_epoch}")
    
    def save_history(self):
        """Save training history to JSON"""
        history_path = self.save_dir / 'training_history.json'
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=4)
        
        self.logger.info(f"Saved training history to {history_path}")


if __name__ == "__main__":
    print("Trainer module loaded successfully")
    print("\nUsage example:")
    print("""
from src.models import create_mobilenet_v3
from src.training.trainer import Trainer
from src.training.losses import get_loss_function
import torch.optim as optim

# Create model
model = create_mobilenet_v3(variant='large', num_classes=8)

# Create optimizer
optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)

# Create scheduler
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=5
)

# Create loss function
criterion = get_loss_function('focal', class_weights=train_dataset.class_weights)

# Create trainer
trainer = Trainer(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    criterion=criterion,
    optimizer=optimizer,
    scheduler=scheduler,
    device='cuda',
    class_names=train_dataset.class_names
)

# Train
trainer.train(epochs=50, early_stopping_patience=10)
    """)
