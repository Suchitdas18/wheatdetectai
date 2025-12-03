"""
YOLOv8 wrapper for wheat disease detection and localization
"""
import torch
import torch.nn as nn
from ultralytics import YOLO
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import numpy as np


class YOLOv8Detector(nn.Module):
    """
    YOLOv8 wrapper for disease detection and localization
    
    Args:
        model_size: YOLO model size (n, s, m, l, x)
        num_classes: Number of disease classes
        pretrained: Load COCO pretrained weights
    """
    
    def __init__(
        self,
        model_size: str = 'n',
        num_classes: int = 8,
        pretrained: bool = True
    ):
        super().__init__()
        
        self.model_size = model_size
        self.num_classes = num_classes
        
        # Create YOLOv8 model
        if pretrained:
            # Load pretrained weights
            model_name = f'yolov8{model_size}.pt'
            self.model = YOLO(model_name)
        else:
            # Load architecture only
            model_name = f'yolov8{model_size}.yaml'
            self.model = YOLO(model_name)
        
        # Note: YOLOv8 handles class count adjustment automatically during training
    
    def forward(self, x: torch.Tensor) -> List[Dict]:
        """
        Forward pass for inference
        
        Args:
            x: Input tensor of shape (B, 3, H, W)
            
        Returns:
            List of detection results
        """
        # YOLOv8 expects numpy array or path
        # For batch processing, iterate over batch
        results = self.model(x, verbose=False)
        return results
    
    def train_model(
        self,
        data_yaml: Path,
        epochs: int = 50,
        imgsz: int = 640,
        batch: int = 16,
        device: str = 'cuda',
        **kwargs
    ):
        """
        Train YOLOv8 model
        
        Args:
            data_yaml: Path to dataset YAML config
            epochs: Number of training epochs
            imgsz: Input image size
            batch: Batch size
            device: Device to train on
            **kwargs: Additional training arguments
        """
        results = self.model.train(
            data=str(data_yaml),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device=device,
            **kwargs
        )
        return results
    
    def predict(
        self,
        source,
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int = 640,
        device: str = 'cuda',
        save: bool = False,
        **kwargs
    ) -> List:
        """
        Run inference on images
        
        Args:
            source: Image path, directory, or numpy array
            conf: Confidence threshold
            iou: IoU threshold for NMS
            imgsz: Input image size
            device: Device to run on
            save: Save annotated images
            **kwargs: Additional prediction arguments
            
        Returns:
            List of detection results
        """
        results = self.model.predict(
            source=source,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            device=device,
            save=save,
            verbose=False,
            **kwargs
        )
        return results
    
    def export_model(
        self,
        format: str = 'onnx',
        imgsz: int = 640,
        optimize: bool = True,
        **kwargs
    ) -> Path:
        """
        Export model to various formats
        
        Args:
            format: Export format (onnx, tflite, coreml, etc.)
            imgsz: Input image size
            optimize: Apply optimizations
            **kwargs: Additional export arguments
            
        Returns:
            Path to exported model
        """
        exported_path = self.model.export(
            format=format,
            imgsz=imgsz,
            optimize=optimize,
            **kwargs
        )
        return Path(exported_path)
    
    def get_detection_boxes(
        self,
        results: List,
        confidence_threshold: float = 0.5
    ) -> List[Dict[str, any]]:
        """
        Extract bounding boxes and labels from results
        
        Args:
            results: YOLOv8 prediction results
            confidence_threshold: Minimum confidence
            
        Returns:
            List of detections with boxes, labels, and scores
        """
        detections = []
        
        for result in results:
            boxes = result.boxes
            
            for i in range(len(boxes)):
                conf = float(boxes.conf[i])
                
                if conf >= confidence_threshold:
                    detection = {
                        'bbox': boxes.xyxy[i].cpu().numpy().tolist(),  # [x1, y1, x2, y2]
                        'confidence': conf,
                        'class_id': int(boxes.cls[i]),
                        'class_name': result.names[int(boxes.cls[i])]
                    }
                    detections.append(detection)
        
        return detections


def create_yolo_config(
    train_dir: Path,
    val_dir: Path,
    class_names: List[str],
    output_file: Path
) -> None:
    """
    Create YOLOv8 dataset configuration file
    
    Args:
        train_dir: Training images directory
        val_dir: Validation images directory
        class_names: List of class names
        output_file: Output YAML file path
    """
    config = f"""# YOLOv8 Dataset Configuration for Wheat Disease Detection
path: {train_dir.parent.absolute()}
train: {train_dir.name}
val: {val_dir.name}

# Classes
nc: {len(class_names)}
names: {class_names}
"""
    
    output_file.write_text(config)
    print(f"Created YOLO config: {output_file}")


class DiseaseLocalizer(nn.Module):
    """
    Hybrid model combining YOLOv8 detection with classification
    1. Detect lesion regions with YOLO
    2. Classify each detected region with EfficientNet
    """
    
    def __init__(
        self,
        yolo_model_path: Path,
        classifier_model_path: Path,
        num_classes: int = 8
    ):
        super().__init__()
        
        # Load YOLO detector
        self.detector = YOLO(str(yolo_model_path))
        
        # Load classifier (placeholder - implement based on your classifier)
        self.classifier = None  # Load your trained classifier here
        
        self.num_classes = num_classes
    
    def forward(
        self,
        image: np.ndarray,
        conf_threshold: float = 0.5
    ) -> List[Dict]:
        """
        Detect and classify diseases
        
        Args:
            image: Input image (H, W, 3)
            conf_threshold: Detection confidence threshold
            
        Returns:
            List of detections with disease classification
        """
        # Detect lesion regions
        results = self.detector(image, conf=conf_threshold, verbose=False)
        
        detections = []
        
        for result in results:
            boxes = result.boxes
            
            for i in range(len(boxes)):
                bbox = boxes.xyxy[i].cpu().numpy().astype(int)
                x1, y1, x2, y2 = bbox
                
                # Extract lesion region
                lesion_crop = image[y1:y2, x1:x2]
                
                # Classify lesion (if classifier is loaded)
                if self.classifier is not None:
                    # Preprocess crop
                    # lesion_tensor = preprocess_crop(lesion_crop)
                    # class_logits = self.classifier(lesion_tensor)
                    # class_pred = torch.argmax(class_logits, dim=1)
                    pass
                
                detection = {
                    'bbox': bbox.tolist(),
                    'detection_conf': float(boxes.conf[i]),
                    'lesion_area': (x2 - x1) * (y2 - y1),
                    # Add classification results here
                }
                
                detections.append(detection)
        
        return detections


if __name__ == "__main__":
    print("YOLOv8 Detector loaded")
    
    # Test model creation
    detector = YOLOv8Detector(model_size='n', num_classes=8)
    
    print(f"\nModel: YOLOv8-{detector.model_size}")
    print(f"Classes: {detector.num_classes}")
    
    # Example: Create dataset config
    print("\nTo train YOLOv8:")
    print("1. Prepare dataset in YOLO format (images + labels)")
    print("2. Create config: create_yolo_config(...)")
    print("3. Train: detector.train_model(data_yaml='data.yaml')")
    print("4. Export: detector.export_model(format='onnx')")
