"""
Main training script for wheat disease detection models
"""
import torch
import torch.optim as optim
from pathlib import Path
import argparse
import sys

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.data import create_dataloaders
from src.models import create_mobilenet_v3, create_efficientnet
from src.training import Trainer, get_loss_function
from src.utils.config import settings, create_directories
from src.utils.logger import setup_logger


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Train wheat disease detection model')
    
    # Model arguments
    parser.add_argument('--model', type=str, default='mobilenet_v3',
                       choices=['mobilenet_v3', 'efficientnet_b3'],
                       help='Model architecture')
    parser.add_argument('--pretrained', action='store_true', default=True,
                       help='Use pretrained weights')
    
    # Data arguments
    parser.add_argument('--data-dir', type=str, default='data/raw',
                       help='Data directory')
    parser.add_argument('--annotations', type=str, default='data/annotations/dataset.csv',
                       help='Annotations CSV file')
    parser.add_argument('--image-size', type=int, default=224,
                       help='Input image size')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--num-workers', type=int, default=4,
                       help='Number of data loader workers')
    
    # Training arguments
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=1e-4,
                       help='Learning rate')
    parser.add_argument('--weight-decay', type=float, default=1e-5,
                       help='Weight decay')
    parser.add_argument('--early-stopping', type=int, default=10,
                       help='Early stopping patience')
    
    # Loss arguments
    parser.add_argument('--loss', type=str, default='focal',
                       choices=['focal', 'ce', 'smooth', 'combined'],
                       help='Loss function')
    parser.add_argument('--gamma', type=float, default=2.0,
                       help='Focal loss gamma parameter')
    
    # Other arguments
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use (cuda/cpu)')
    parser.add_argument('--save-dir', type=str, default='models/checkpoints',
                       help='Directory to save checkpoints')
    parser.add_argument('--resume', type=str, default=None,
                       help='Resume from checkpoint')
    
    return parser.parse_args()


def main():
    """Main training function"""
    args = parse_args()
    
    # Create directories
    create_directories()
    
    # Setup logger
    logger = setup_logger('train', log_level='INFO')
    
    logger.info("="* 70)
    logger.info("WheatDetect AI - Training Script")
    logger.info("=" * 70)
    
    # Print configuration
    logger.info(f"Model: {args.model}")
    logger.info(f"Image size: {args.image_size}")
    logger.info(f"Batch size: {args.batch_size}")
    logger.info(f"Learning rate: {args.lr}")
    logger.info(f"Epochs: {args.epochs}")
    logger.info(f"Loss function: {args.loss}")
    logger.info(f"Device: {args.device}")
    
    # Check if CUDA is available
    if args.device == 'cuda' and not torch.cuda.is_available():
        logger.warning("CUDA not available, using CPU")
        args.device = 'cpu'
    
    # Create dataloaders
    logger.info("\nCreating dataloaders...")
    try:
        train_loader, val_loader, test_loader = create_dataloaders(
            data_dir=Path(args.data_dir),
            annotations_file=Path(args.annotations),
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            image_size=args.image_size
        )
        
        logger.info(f"Train samples: {len(train_loader.dataset)}")
        logger.info(f"Val samples: {len(val_loader.dataset)}")
        logger.info(f"Test samples: {len(test_loader.dataset)}")
        
        # Get class names
        class_names = train_loader.dataset.class_names
        num_classes = len(class_names)
        logger.info(f"Classes ({num_classes}): {class_names}")
        
    except Exception as e:
        logger.error(f"Failed to create dataloaders: {e}")
        logger.error("Please ensure data directory and annotations file exist")
        return
    
    # Create model
    logger.info(f"\nCreating {args.model} model...")
    if args.model == 'mobilenet_v3':
        model = create_mobilenet_v3(
            variant='large',
            num_classes=num_classes,
            pretrained=args.pretrained
        )
    elif args.model == 'efficientnet_b3':
        model = create_efficientnet(
            variant='b3',
            num_classes=num_classes,
            pretrained=args.pretrained
        )
    else:
        raise ValueError(f"Unknown model: {args.model}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total parameters: {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")
    
    # Create loss function
    class_weights = train_loader.dataset.class_weights
    criterion = get_loss_function(
        loss_type=args.loss,
        class_weights=class_weights,
        gamma=args.gamma
    )
    logger.info(f"Loss function: {args.loss}")
    
    # Create optimizer
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    logger.info(f"Optimizer: AdamW (lr={args.lr}, wd={args.weight_decay})")
    
    # Create scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=5,
        verbose=True
    )
    logger.info("Scheduler: ReduceLROnPlateau")
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=args.device,
        class_names=class_names,
        save_dir=Path(args.save_dir),
        logger=logger
    )
    
    # Resume from checkpoint if specified
    if args.resume:
        logger.info(f"Resuming from checkpoint: {args.resume}")
        trainer.load_checkpoint(Path(args.resume))
    
    # Train
    logger.info("\n" + "=" * 70)
    logger.info("Starting training...")
    logger.info("=" * 70 + "\n")
    
    trainer.train(
        epochs=args.epochs,
        early_stopping_patience=args.early_stopping,
        save_best_only=False,
        verbose=True
    )
    
    logger.info("\n" + "=" * 70)
    logger.info("Training completed!")
    logger.info(f"Best validation loss: {trainer.best_val_loss:.4f}")
    logger.info(f"Best validation accuracy: {trainer.best_val_acc:.4f}")
    logger.info(f"Checkpoints saved to: {args.save_dir}")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
