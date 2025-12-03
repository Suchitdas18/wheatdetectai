"""
Single image inference predictor
"""
import torch
import torch.nn as nn
import numpy as np
import cv2
from pathlib import Path
from typing import Dict, List, Union, Optional, Tuple
import albumentations as A

from ..data.augmentation import get_val_transforms, get_tta_transforms
from ..data.preprocessing import preprocess_image


class DiseasePredictor:
    """
    Predictor for wheat disease classification
    
    Args:
        model: Trained PyTorch model
        class_names: List of disease class names
        device: Device to run inference on
        image_size: Input image size for model
        use_tta: Use Test-Time Augmentation
        confidence_threshold: Minimum confidence for positive predictions
    """
    
    def __init__(
        self,
        model: nn.Module,
        class_names: List[str],
        device: str = 'cuda',
        image_size: int = 224,
        use_tta: bool = False,
        confidence_threshold: float = 0.5
    ):
        self.model = model.to(device)
        self.model.eval()
        
        self.class_names = class_names
        self.device = device
        self.image_size = image_size
        self.use_tta = use_tta
        self.confidence_threshold = confidence_threshold
        
        # Get transforms
        self.transform = get_val_transforms(image_size=image_size)
        
        if use_tta:
            self.tta_transforms = get_tta_transforms(image_size=image_size)
    
    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: Path,
        model_class,
        device: str = 'cuda',
        **kwargs
    ):
        """
        Load predictor from checkpoint
        
        Args:
            checkpoint_path: Path to model checkpoint
            model_class: Model class (e.g., MobileNetV3Classifier)
            device: Device to load model on
            **kwargs: Additional arguments for predictor
            
        Returns:
            DiseasePredictor instance
        """
        checkpoint = torch.load(checkpoint_path, map_location=device)
        
        # Get class names and num_classes from checkpoint
        class_names = checkpoint.get('class_names', [f"Class_{i}" for i in range(8)])
        num_classes = len(class_names)
        
        # Create model
        model = model_class(num_classes=num_classes)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        return cls(
            model=model,
            class_names=class_names,
            device=device,
            **kwargs
        )
    
    def predict(
        self,
        image: Union[str, Path, np.ndarray],
        return_probabilities: bool = True,
        preprocess: bool = True
    ) -> Dict:
        """
        Predict disease class for a single image
        
        Args:
            image: Image path or numpy array (H, W, C)
            return_probabilities: Return class probabilities
            preprocess: Apply preprocessing (CLAHE, etc.)
            
        Returns:
            Dictionary with prediction results
        """
        # Load image if path provided
        if isinstance(image, (str, Path)):
            image = cv2.imread(str(image))
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Preprocess if requested
        if preprocess:
            try:
                # Apply preprocessing
                from ..data.preprocessing import apply_clahe
                image = apply_clahe(image)
            except:
                pass
        
        # Apply transforms and get prediction
        if self.use_tta:
            prediction = self._predict_with_tta(image)
        else:
            prediction = self._predict_single(image)
        
        # Get predicted class
        predicted_class = int(np.argmax(prediction))
        confidence = float(prediction[predicted_class])
        
        # Build result dictionary
        result = {
            'predicted_class': predicted_class,
            'predicted_label': self.class_names[predicted_class],
            'confidence': confidence,
            'is_diseased': predicted_class != 0,  # Assuming class 0 is "Healthy"
            'meets_threshold': confidence >= self.confidence_threshold
        }
        
        if return_probabilities:
            result['probabilities'] = prediction.tolist()
            result['class_probabilities'] = {
                name: float(prob) 
                for name, prob in zip(self.class_names, prediction)
            }
        
        return result
    
    def _predict_single(self, image: np.ndarray) -> np.ndarray:
        """Predict with single forward pass"""
        # Apply transform
        transformed = self.transform(image=image)
        image_tensor = transformed['image'].unsqueeze(0).to(self.device)
        
        # Inference
        with torch.no_grad():
            logits = self.model(image_tensor)
            probabilities = torch.softmax(logits, dim=1)
        
        return probabilities.cpu().numpy()[0]
    
    def _predict_with_tta(self, image: np.ndarray) -> np.ndarray:
        """Predict with Test-Time Augmentation"""
        all_predictions = []
        
        for transform in self.tta_transforms:
            transformed = transform(image=image)
            image_tensor = transformed['image'].unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                logits = self.model(image_tensor)
                probabilities = torch.softmax(logits, dim=1)
            
            all_predictions.append(probabilities.cpu().numpy()[0])
        
        # Average predictions
        avg_prediction = np.mean(all_predictions, axis=0)
        
        return avg_prediction
    
    def predict_batch(
        self,
        images: List[Union[str, Path, np.ndarray]],
        batch_size: int = 16
    ) -> List[Dict]:
        """
        Predict on a batch of images
        
        Args:
            images: List of image paths or numpy arrays
            batch_size: Batch size for inference
            
        Returns:
            List of prediction dictionaries
        """
        results = []
        
        for i in range(0, len(images), batch_size):
            batch = images[i:i + batch_size]
            batch_results = []
            
            # Process each image in batch
            for image in batch:
                result = self.predict(image)
                batch_results.append(result)
            
            results.extend(batch_results)
        
        return results
    
    def get_model_info(self) -> Dict:
        """Get information about the loaded model"""
        num_params = sum(p.numel() for p in self.model.parameters())
        num_trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        return {
            'num_classes': len(self.class_names),
            'class_names': self.class_names,
            'image_size': self.image_size,
            'total_parameters': num_params,
            'trainable_parameters': num_trainable,
            'device': self.device,
            'use_tta': self.use_tta,
            'confidence_threshold': self.confidence_threshold
        }


def export_model_to_onnx(
    model: nn.Module,
    output_path: Path,
    image_size: int = 224,
    opset_version: int = 14,
    dynamic_axes: bool = True
):
    """
    Export PyTorch model to ONNX format
    
    Args:
        model: PyTorch model to export
        output_path: Path to save ONNX model
        image_size: Input image size
        opset_version: ONNX opset version
        dynamic_axes: Enable dynamic batch size
    """
    model.eval()
    model.cpu()
    
    # Create dummy input
    dummy_input = torch.randn(1, 3, image_size, image_size)
    
    # Define dynamic axes if requested
    if dynamic_axes:
        dynamic_axes_dict = {
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    else:
        dynamic_axes_dict = None
    
    # Export
    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes=dynamic_axes_dict
    )
    
    print(f"Exported ONNX model to {output_path}")
    
    # Verify ONNX model
    try:
        import onnx
        onnx_model = onnx.load(str(output_path))
        onnx.checker.check_model(onnx_model)
        print("ONNX model verification successful")
    except ImportError:
        print("Install 'onnx' package to verify exported model")
    except Exception as e:
        print(f"ONNX model verification failed: {e}")


if __name__ == "__main__":
    print("Disease Predictor module loaded")
    print("\nUsage example:")
    print("""
from src.inference.predictor import DiseasePredictor
from src.models import create_mobilenet_v3

# Option 1: Load from checkpoint
predictor = DiseasePredictor.from_checkpoint(
    checkpoint_path='models/production/best.pth',
    model_class=create_mobilenet_v3,
    device='cuda',
    use_tta=False
)

# Option 2: Create from existing model
model = create_mobilenet_v3(num_classes=8)
# ... load weights ...
predictor = DiseasePredictor(
    model=model,
    class_names=['Healthy', 'Yellow Rust', ...],
    device='cuda'
)

# Predict single image
result = predictor.predict('path/to/image.jpg')
print(f"Predicted: {result['predicted_label']} ({result['confidence']:.2f})")

# Predict batch
images = ['img1.jpg', 'img2.jpg', 'img3.jpg']
results = predictor.predict_batch(images, batch_size=16)
    """)
