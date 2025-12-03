"""
Dependency injection for FastAPI
"""
from functools import lru_cache
import torch
from pathlib import Path

from ..src.inference.predictor import DiseasePredictor
from ..src.models import create_mobilenet_v3
from ..src.utils.config import settings


# Global predictor instance
_predictor = None


def get_predictor() -> DiseasePredictor:
    """
    Get or create predictor instance (singleton pattern)
    
    Returns:
        DiseasePredictor instance
    """
    global _predictor
    
    if _predictor is None:
        # Load model
        model_path = settings.MODELS_DIR / 'production' / 'best.pth'
        
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found at {model_path}")
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=settings.INFERENCE_DEVICE)
        
        # Get class names
        class_names = checkpoint.get('class_names', settings.DISEASE_CLASSES)
        num_classes = len(class_names)
        
        # Create model
        model = create_mobilenet_v3(
            variant='large',
            num_classes=num_classes,
            pretrained=False
        )
        
        # Load weights
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # Create predictor
        _predictor = DiseasePredictor(
            model=model,
            class_names=class_names,
            device=settings.INFERENCE_DEVICE,
            image_size=settings.IMAGE_SIZE,
            use_tta=settings.TTA_ENABLED,
            confidence_threshold=settings.CONFIDENCE_THRESHOLD
        )
        
        print(f"Loaded model from {model_path}")
        print(f"Device: {settings.INFERENCE_DEVICE}")
        print(f"Classes: {class_names}")
    
    return _predictor


def reload_predictor():
    """Reload predictor (useful for model updates)"""
    global _predictor
    _predictor = None
    return get_predictor()
