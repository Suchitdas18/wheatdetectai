"""
Complete inference pipeline demonstration script
Shows end-to-end workflow from image to prediction
"""
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import argparse
from src.inference import DiseasePredictor
from src.models import create_mobilenet_v3, create_efficientnet
from src.utils.logger import setup_logger


def parse_args():
    parser = argparse.ArgumentParser(description='Run inference on wheat images')
    parser.add_argument('--image', type=str, required=True,
                       help='Path to input image')
    parser.add_argument('--model-path', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--model-type', type=str, default='mobilenet_v3',
                       choices=['mobilenet_v3', 'efficientnet_b3'],
                       help='Model architecture')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use (cuda/cpu)')
    parser.add_argument('--use-tta', action='store_true',
                       help='Use Test-Time Augmentation')
    parser.add_argument('--visualize', action='store_true',
                       help='Visualize prediction')
    
    return parser.parse_args()


def visualize_prediction(image_path: str, result: dict):
    """Visualize prediction with image and results"""
    import cv2
    import matplotlib.pyplot as plt
    import numpy as np
    
    # Load image
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Create figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Show image
    ax1.imshow(image)
    ax1.set_title('Input Image')
    ax1.axis('off')
    
    # Show probabilities
    if 'class_probabilities' in result:
        classes = list(result['class_probabilities'].keys())
        probs = list(result['class_probabilities'].values())
        
        colors = ['red' if i == result['predicted_class'] else 'gray' 
                 for i in range(len(classes))]
        
        ax2.barh(classes, probs, color=colors)
        ax2.set_xlabel('Probability')
        ax2.set_xlim([0, 1])
        ax2.set_title('Class Probabilities')
        ax2.grid(axis='x', alpha=0.3)
        
        # Add value labels
        for i, (c, p) in enumerate(zip(classes, probs)):
            ax2.text(p + 0.02, i, f'{p:.3f}', va='center')
    
    plt.tight_layout()
    plt.show()


def print_result(result: dict):
    """Print formatted prediction result"""
    print("\n" + "=" * 70)
    print("PREDICTION RESULT")
    print("=" * 70)
    print(f"\n🌾 Predicted Disease: {result['predicted_label']}")
    print(f"📊 Confidence: {result['confidence']:.2%}")
    print(f"🚨 Disease Detected: {'Yes' if result['is_diseased'] else 'No'}")
    print(f"✓ Meets Threshold: {'Yes' if result['meets_threshold'] else 'No'}")
    
    if 'class_probabilities' in result:
        print("\n📈 Class Probabilities:")
        print("-" * 70)
        for class_name, prob in result['class_probabilities'].items():
            bar = '█' * int(prob * 50)
            print(f"  {class_name:<25} {prob:>6.2%} {bar}")
    
    if 'processing_time_ms' in result:
        print(f"\n⏱️ Processing Time: {result['processing_time_ms']:.2f}ms")
    
    print("=" * 70 + "\n")


def main():
    args = parse_args()
    
    # Setup logger
    logger = setup_logger('inference', log_level='INFO')
    
    logger.info("WheatDetect AI - Inference Demo")
    logger.info("=" * 70)
    
    # Check if image exists
    image_path = Path(args.image)
    if not image_path.exists():
        logger.error(f"Image not found: {image_path}")
        return
    
    # Check if model exists
    model_path = Path(args.model_path)
    if not model_path.exists():
        logger.error(f"Model checkpoint not found: {model_path}")
        logger.info("Please train a model first using: python scripts/train.py")
        return
    
    # Check device
    if args.device == 'cuda' and not torch.cuda.is_available():
        logger.warning("CUDA not available, using CPU")
        args.device = 'cpu'
    
    logger.info(f"Loading model from: {model_path}")
    logger.info(f"Model type: {args.model_type}")
    logger.info(f"Device: {args.device}")
    
    # Load model
    try:
        if args.model_type == 'mobilenet_v3':
            model_class = lambda **kwargs: create_mobilenet_v3(**kwargs)
        else:
            model_class = lambda **kwargs: create_efficientnet(**kwargs)
        
        predictor = DiseasePredictor.from_checkpoint(
            checkpoint_path=model_path,
            model_class=model_class,
            device=args.device,
            use_tta=args.use_tta
        )
        
        logger.info("Model loaded successfully")
        
        # Get model info
        model_info = predictor.get_model_info()
        logger.info(f"Classes: {model_info['num_classes']}")
        logger.info(f"Parameters: {model_info['total_parameters']:,}")
        
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        return
    
    # Run inference
    logger.info(f"\nProcessing image: {image_path}")
    
    try:
        import time
        start_time = time.time()
        
        result = predictor.predict(
            image=str(image_path),
            return_probabilities=True,
            preprocess=True
        )
        
        processing_time = (time.time() - start_time) * 1000
        result['processing_time_ms'] = processing_time
        
        # Print result
        print_result(result)
        
        # Visualize if requested
        if args.visualize:
            visualize_prediction(str(image_path), result)
        
        # Provide recommendations
        if result['is_diseased'] and result['meets_threshold']:
            print("⚠️ RECOMMENDATIONS:")
            print("-" * 70)
            disease = result['predicted_label']
            
            recommendations = {
                'Yellow Rust': [
                    'Apply fungicide (triazoles or strobilurins)',
                    'Monitor weather conditions (cool, wet conditions favor spread)',
                    'Remove infected plants if early detection'
                ],
                'Brown Rust': [
                    'Apply foliar fungicides',
                    'Ensure proper plant spacing for air circulation',
                    'Scout fields regularly for early symptoms'
                ],
                'Powdery Mildew': [
                    'Apply sulfur-based or systemic fungicides',
                    'Reduce nitrogen fertilization',
                    'Improve air circulation around plants'
                ],
                'Septoria': [
                    'Apply fungicide at flag leaf emergence',
                    'Rotate crops to reduce inoculum',
                    'Remove crop residue after harvest'
                ]
            }
            
            if disease in recommendations:
                for i, rec in enumerate(recommendations[disease], 1):
                    print(f"  {i}. {rec}")
            else:
                print(f"  Consult local agricultural extension for {disease} treatment")
            
            print("=" * 70 + "\n")
        
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
