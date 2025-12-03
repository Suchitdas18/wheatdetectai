"""
Disease heatmap generation from drone imagery predictions
"""
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_bounds
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from typing import List, Dict, Optional, Tuple
import cv2


class DiseaseHeatmapGenerator:
    """
    Generate disease probability heatmaps from tile predictions
    
    Args:
        original_geotiff: Path to original GeoTIFF orthomosaic
        tiles_metadata: DataFrame with tile metadata
        tile_size: Size of tiles used for predictions
    """
    
    def __init__(
        self,
        original_geotiff: Path,
        tiles_metadata: pd.DataFrame,
        tile_size: int = 512
    ):
        self.original_geotiff = Path(original_geotiff)
        self.tiles_metadata = tiles_metadata
        self.tile_size = tile_size
        
        # Open original GeoTIFF to get metadata
        with rasterio.open(self.original_geotiff) as src:
            self.width = src.width
            self.height = src.height
            self.crs = src.crs
            self.transform = src.transform
            self.bounds = src.bounds
    
    def create_heatmap(
        self,
        predictions: List[Dict],
        output_path: Path,
        disease_class: Optional[int] = None,
        colormap: str = 'RdYlGn_r',
        alpha: float = 0.7
    ):
        """
        Create disease probability heatmap
        
        Args:
            predictions: List of prediction dictionaries with keys:
                        ['tile_id', 'probabilities', 'prediction']
            output_path: Path to save heatmap GeoTIFF
            disease_class: Specific disease class to visualize (None = max probability)
            colormap: Matplotlib colormap name
            alpha: Transparency (0=transparent, 1=opaque)
        """
        # Initialize heatmap array
        heatmap = np.zeros((self.height, self.width), dtype=np.float32)
        count_map = np.zeros((self.height, self.width), dtype=np.int32)
        
        # Map predictions to spatial locations
        for pred in predictions:
            tile_id = pred['tile_id']
            probs = np.array(pred['probabilities'])
            
            # Get tile metadata
            tile_meta = self.tiles_metadata[self.tiles_metadata['tile_id'] == tile_id]
            
            if len(tile_meta) == 0:
                continue
            
            tile_meta = tile_meta.iloc[0]
            pixel_x = int(tile_meta['pixel_x'])
            pixel_y = int(tile_meta['pixel_y'])
            width = min(int(tile_meta['width']), self.tile_size)
            height = min(int(tile_meta['height']), self.tile_size)
            
            # Get disease probability
            if disease_class is not None:
                prob = probs[disease_class]
            else:
                # Use maximum probability (excluding healthy class if it's class 0)
                prob = np.max(probs[1:]) if len(probs) > 1 else np.max(probs)
            
            # Add to heatmap (handle overlaps by averaging)
            try:
                heatmap[pixel_y:pixel_y+height, pixel_x:pixel_x+width] += prob
                count_map[pixel_y:pixel_y+height, pixel_x:pixel_x+width] += 1
            except Exception as e:
                print(f"Error adding tile {tile_id} to heatmap: {e}")
        
        # Average overlapping regions
        count_map[count_map == 0] = 1  # Avoid division by zero
        heatmap = heatmap / count_map
        
        # Save as GeoTIFF
        self._save_geotiff(heatmap, output_path)
        
        # Also save visualization
        vis_path = output_path.with_suffix('.png')
        self._save_visualization(heatmap, vis_path, colormap, alpha)
        
        print(f"Saved heatmap to {output_path}")
        print(f"Saved visualization to {vis_path}")
        
        return heatmap
    
    def create_multi_class_heatmap(
        self,
        predictions: List[Dict],
        output_dir: Path,
        class_names: List[str]
    ):
        """
        Create separate heatmaps for each disease class
        
        Args:
            predictions: List of prediction dictionaries
            output_dir: Directory to save heatmaps
            class_names: List of disease class names
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        heatmaps = {}
        
        for class_id, class_name in enumerate(class_names):
            print(f"Generating heatmap for {class_name}...")
            
            output_path = output_dir / f"{class_name.replace(' ', '_').lower()}_heatmap.tif"
            
            heatmap = self.create_heatmap(
                predictions=predictions,
                output_path=output_path,
                disease_class=class_id
            )
            
            heatmaps[class_name] = heatmap
        
        return heatmaps
    
    def _save_geotiff(self, heatmap: np.ndarray, output_path: Path):
        """Save heatmap as GeoTIFF with proper georeferencing"""
        output_path = Path(output_path)
        
        with rasterio.open(
            output_path,
            'w',
            driver='GTiff',
            height=heatmap.shape[0],
            width=heatmap.shape[1],
            count=1,
            dtype=heatmap.dtype,
            crs=self.crs,
            transform=self.transform,
            compress='lzw'
        ) as dst:
            dst.write(heatmap, 1)
    
    def _save_visualization(
        self,
        heatmap: np.ndarray,
        output_path: Path,
        colormap: str,
        alpha: float
    ):
        """Save colored visualization of heatmap"""
        # Apply colormap
        cmap = plt.get_cmap(colormap)
        colored = cmap(heatmap)
        
        # Convert to RGB (0-255)
        rgb = (colored[:, :, :3] * 255).astype(np.uint8)
        
        # Apply alpha
        if alpha < 1.0:
            # Load original image if available
            try:
                with rasterio.open(self.original_geotiff) as src:
                    original = src.read([1, 2, 3])
                    original = np.transpose(original, (1, 2, 0))
                    
                    # Resize if needed
                    if original.shape[:2] != rgb.shape[:2]:
                        original = cv2.resize(original, (rgb.shape[1], rgb.shape[0]))
                    
                    # Blend
                    rgb = (alpha * rgb + (1 - alpha) * original).astype(np.uint8)
            except:
                pass
        
        # Save
        cv2.imwrite(str(output_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    
    def create_severity_map(
        self,
        predictions: List[Dict],
        output_path: Path,
        severity_thresholds: Dict[str, float] = None
    ):
        """
        Create categorical severity map (Low/Medium/High risk)
        
        Args:
            predictions: List of prediction dictionaries
            output_path: Output path for severity map
            severity_thresholds: Thresholds for severity levels
        """
        if severity_thresholds is None:
            severity_thresholds = {
                'low': 0.3,
                'medium': 0.6,
                'high': 0.85
            }
        
        # Create base heatmap
        heatmap = np.zeros((self.height, self.width), dtype=np.float32)
        count_map = np.zeros((self.height, self.width), dtype=np.int32)
        
        for pred in predictions:
            tile_id = pred['tile_id']
            probs = np.array(pred['probabilities'])
            
            tile_meta = self.tiles_metadata[self.tiles_metadata['tile_id'] == tile_id]
            if len(tile_meta) == 0:
                continue
            
            tile_meta = tile_meta.iloc[0]
            pixel_x = int(tile_meta['pixel_x'])
            pixel_y = int(tile_meta['pixel_y'])
            width = min(int(tile_meta['width']), self.tile_size)
            height = min(int(tile_meta['height']), self.tile_size)
            
            # Maximum disease probability (excluding healthy)
            disease_prob = np.max(probs[1:]) if len(probs) > 1 else 0.0
            
            try:
                heatmap[pixel_y:pixel_y+height, pixel_x:pixel_x+width] += disease_prob
                count_map[pixel_y:pixel_y+height, pixel_x:pixel_x+width] += 1
            except:
                pass
        
        count_map[count_map == 0] = 1
        heatmap = heatmap / count_map
        
        # Create categorical severity map
        severity_map = np.zeros_like(heatmap, dtype=np.uint8)
        severity_map[heatmap >= severity_thresholds['high']] = 3  # High
        severity_map[(heatmap >= severity_thresholds['medium']) & (heatmap < severity_thresholds['high'])] = 2  # Medium
        severity_map[(heatmap >= severity_thresholds['low']) & (heatmap < severity_thresholds['medium'])] = 1  # Low
        
        # Save as GeoTIFF
        with rasterio.open(
            output_path,
            'w',
            driver='GTiff',
            height=severity_map.shape[0],
            width=severity_map.shape[1],
            count=1,
            dtype=severity_map.dtype,
            crs=self.crs,
            transform=self.transform,
            compress='lzw'
        ) as dst:
            dst.write(severity_map, 1)
        
        # Create visualization
        colors = ['green', 'yellow', 'orange', 'red']
        cmap = mcolors.ListedColormap(colors)
        bounds = [0, 1, 2, 3, 4]
        norm = mcolors.BoundaryNorm(bounds, cmap.N)
        
        plt.figure(figsize=(12, 10))
        plt.imshow(severity_map, cmap=cmap, norm=norm)
        plt.colorbar(ticks=[0.5, 1.5, 2.5, 3.5], 
                    label='Disease Severity',
                    format=plt.FuncFormatter(lambda x, p: ['Healthy', 'Low', 'Medium', 'High'][int(x)]))
        plt.title('Disease Severity Map')
        plt.axis('off')
        plt.tight_layout()
        plt.savefig(output_path.with_suffix('.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Saved severity map to {output_path}")
        
        return severity_map


if __name__ == "__main__":
    print("Disease Heatmap Generator module loaded")
    print("\nUsage example:")
    print("""
import pandas as pd
from src.geospatial.heatmap import DiseaseHeatmapGenerator

# Load tile metadata
tiles_metadata = pd.read_csv('data/drone_imagery/tiles_metadata.csv')

# Create predictions (example structure)
predictions = [
    {
        'tile_id': 0,
        'probabilities': [0.1, 0.6, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0],
        'prediction': 1
    },
    # ... more predictions
]

# Create heatmap generator
heatmap_gen = DiseaseHeatmapGenerator(
    original_geotiff='data/drone_imagery/orthomosaic.tif',
    tiles_metadata=tiles_metadata,
    tile_size=512
)

# Generate heatmaps
heatmap_gen.create_multi_class_heatmap(
    predictions=predictions,
    output_dir='outputs/heatmaps',
    class_names=['Healthy', 'Yellow Rust', 'Brown Rust', ...]
)

# Generate severity map
heatmap_gen.create_severity_map(
    predictions=predictions,
    output_path='outputs/severity_map.tif'
)
    """)
