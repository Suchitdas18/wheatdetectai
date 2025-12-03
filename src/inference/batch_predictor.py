"""
Batch predictor for drone imagery tiles
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import pandas as pd
from pathlib import Path
from typing import List, Dict, Optional
from tqdm import tqdm

from ..data.dataset import DroneImageryDataset
from ..geospatial.heatmap import DiseaseHeatmapGenerator


class BatchPredictor:
    """
    Batch predictor for processing large numbers of tiles from drone imagery
    
    Args:
        model: Trained PyTorch model
        class_names: List of disease class names
        device: Device to run inference on
        batch_size: Batch size for inference
        num_workers: Number of data loader workers
    """
    
    def __init__(
        self,
        model: nn.Module,
        class_names: List[str],
        device: str = 'cuda',
        batch_size: int = 32,
        num_workers: int = 4
    ):
        self.model = model.to(device)
        self.model.eval()
        
        self.class_names = class_names
        self.device = device
        self.batch_size = batch_size
        self.num_workers = num_workers
    
    def predict_tiles(
        self,
        tiles_dir: Path,
        metadata_csv: Path,
        image_size: int = 512
    ) -> List[Dict]:
        """
        Predict disease classes for all tiles
        
        Args:
            tiles_dir: Directory containing tiles
            metadata_csv: CSV with tile metadata
            image_size: Tile image size
            
        Returns:
            List of prediction dictionaries
        """
        # Create dataset
        dataset = DroneImageryDataset(
            tiles_dir=tiles_dir,
            metadata_file=metadata_csv,
            image_size=image_size
        )
        
        # Create dataloader
        dataloader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )
        
        # Run predictions
        all_predictions = []
        
        print(f"Processing {len(dataset)} tiles...")
        
        with torch.no_grad():
            for images, metadata_batch in tqdm(dataloader, desc="Predicting"):
                images = images.to(self.device)
                
                # Forward pass
                logits = self.model(images)
                probabilities = torch.softmax(logits, dim=1)
                predictions = torch.argmax(probabilities, dim=1)
                
                # Convert to numpy
                probs_np = probabilities.cpu().numpy()
                preds_np = predictions.cpu().numpy()
                
                # Store results
                for i in range(len(images)):
                    result = {
                        'tile_id': metadata_batch['tile_id'][i] if isinstance(metadata_batch['tile_id'], list) else int(metadata_batch['tile_id'][i]),
                        'geo_x': float(metadata_batch['geo_x'][i]) if 'geo_x' in metadata_batch else None,
                        'geo_y': float(metadata_batch['geo_y'][i]) if 'geo_y' in metadata_batch else None,
                        'prediction': int(preds_np[i]),
                        'predicted_label': self.class_names[preds_np[i]],
                        'confidence': float(probs_np[i, preds_np[i]]),
                        'probabilities': probs_np[i].tolist()
                    }
                    
                    all_predictions.append(result)
        
        return all_predictions
    
    def process_drone_imagery(
        self,
        original_geotiff: Path,
        tiles_dir: Path,
        metadata_csv: Path,
        output_dir: Path,
        image_size: int = 512,
        generate_heatmap: bool = True
    ) -> pd.DataFrame:
        """
        Complete pipeline for processing drone imagery
        
        Args:
            original_geotiff: Path to original orthomosaic
            tiles_dir: Directory with tiles
            metadata_csv: Tile metadata CSV
            output_dir: Output directory for results
            image_size: Tile size
            generate_heatmap: Whether to generate disease heatmaps
            
        Returns:
            DataFrame with all predictions
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Run predictions
        predictions = self.predict_tiles(
            tiles_dir=tiles_dir,
            metadata_csv=metadata_csv,
            image_size=image_size
        )
        
        # Save predictions to CSV
        predictions_df = pd.DataFrame(predictions)
        predictions_csv = output_dir / 'predictions.csv'
        predictions_df.to_csv(predictions_csv, index=False)
        print(f"Saved predictions to {predictions_csv}")
        
        # Generate statistics
        self._generate_statistics(predictions_df, output_dir)
        
        # Generate heatmap if requested
        if generate_heatmap:
            print("Generating disease heatmaps...")
            tiles_metadata = pd.read_csv(metadata_csv)
            
            heatmap_gen = DiseaseHeatmapGenerator(
                original_geotiff=original_geotiff,
                tiles_metadata=tiles_metadata,
                tile_size=image_size
            )
            
            # Multi-class heatmaps
            heatmaps_dir = output_dir / 'heatmaps'
            heatmap_gen.create_multi_class_heatmap(
                predictions=predictions,
                output_dir=heatmaps_dir,
                class_names=self.class_names
            )
            
            # Severity map
            severity_path = output_dir / 'severity_map.tif'
            heatmap_gen.create_severity_map(
                predictions=predictions,
                output_path=severity_path
            )
        
        return predictions_df
    
    def _generate_statistics(self, predictions_df: pd.DataFrame, output_dir: Path):
        """Generate and save prediction statistics"""
        stats = {
            'total_tiles': len(predictions_df),
            'class_distribution': predictions_df['predicted_label'].value_counts().to_dict(),
            'average_confidence': float(predictions_df['confidence'].mean()),
            'diseased_tiles_count': int((predictions_df['prediction'] != 0).sum()),
            'diseased_percentage': float((predictions_df['prediction'] != 0).mean() * 100)
        }
        
        # Save statistics
        import json
        stats_path = output_dir / 'statistics.json'
        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=4)
        
        print("\nPrediction Statistics:")
        print("=" * 50)
        print(f"Total tiles: {stats['total_tiles']}")
        print(f"Diseased tiles: {stats['diseased_tiles_count']} ({stats['diseased_percentage']:.1f}%)")
        print(f"Average confidence: {stats['average_confidence']:.3f}")
        print("\nClass distribution:")
        for class_name, count in stats['class_distribution'].items():
            percentage = (count / stats['total_tiles']) * 100
            print(f"  {class_name}: {count} ({percentage:.1f}%)")
        print("=" * 50)
        
        print(f"\nSaved statistics to {stats_path}")


if __name__ == "__main__":
    print("Batch Predictor module loaded")
    print("\nUsage example:")
    print("""
from src.inference.batch_predictor import BatchPredictor
from src.models import create_efficientnet
import torch

# Load model
model = create_efficientnet(variant='b3', num_classes=8)
checkpoint = torch.load('models/production/best.pth')
model.load_state_dict(checkpoint['model_state_dict'])

# Create batch predictor
predictor = BatchPredictor(
    model=model,
    class_names=['Healthy', 'Yellow Rust', 'Brown Rust', ...],
    device='cuda',
    batch_size=32
)

# Process drone imagery
results_df = predictor.process_drone_imagery(
    original_geotiff='data/drone_imagery/orthomosaic.tif',
    tiles_dir='data/drone_imagery/tiles',
    metadata_csv='data/drone_imagery/tiles_metadata.csv',
    output_dir='outputs/drone_predictions',
    generate_heatmap=True
)

print(f"Processed {len(results_df)} tiles")
    """)
