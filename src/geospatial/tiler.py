"""
GeoTIFF tiling utilities for drone imagery processing
"""
import rasterio
from rasterio.windows import Window
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict, Optional
import pandas as pd
from tqdm import tqdm


class GeoTIFFTiler:
    """
    Tile large GeoTIFF orthomosaics into smaller patches for inference
    
    Args:
        geotiff_path: Path to input GeoTIFF file
        tile_size: Size of tiles (pixels)
        overlap: Overlap between tiles (pixels)
        skip_nodata_threshold: Skip tiles with >X% nodata
    """
    
    def __init__(
        self,
        geotiff_path: Path,
        tile_size: int = 512,
        overlap: int = 64,
        skip_nodata_threshold: float = 0.5
    ):
        self.geotiff_path = Path(geotiff_path)
        self.tile_size = tile_size
        self.overlap = overlap
        self.skip_nodata_threshold = skip_nodata_threshold
        
        # Open rasterio dataset
        self.dataset = rasterio.open(self.geotiff_path)
        
        # Get metadata
        self.width = self.dataset.width
        self.height = self.dataset.height
        self.crs = self.dataset.crs
        self.transform = self.dataset.transform
        self.bounds = self.dataset.bounds
        
        # Calculate stride (tile_size - overlap)
        self.stride = tile_size - overlap
    
    def generate_tiles(
        self,
        output_dir: Path,
        metadata_csv: Optional[Path] = None
    ) -> List[Dict]:
        """
        Generate tiles from the GeoTIFF
        
        Args:
            output_dir: Directory to save tiles
            metadata_csv: Optional CSV path to save tile metadata
            
        Returns:
            List of tile metadata dictionaries
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        tiles_metadata = []
        tile_id = 0
        
        # Calculate number of tiles
        n_tiles_x = (self.width - self.overlap) // self.stride + 1
        n_tiles_y = (self.height - self.overlap) // self.stride + 1
        total_tiles = n_tiles_x * n_tiles_y
        
        print(f"Processing {self.geotiff_path.name}")
        print(f"Image size: {self.width} x {self.height}")
        print(f"Tile size: {self.tile_size} x {self.tile_size}")
        print(f"Overlap: {self.overlap} pixels")
        print(f"Expected tiles: {total_tiles}")
        
        # Iterate over tiles
        progress_bar = tqdm(total=total_tiles, desc="Generating tiles")
        
        for i in range(n_tiles_y):
            for j in range(n_tiles_x):
                # Calculate window position
                x_offset = j * self.stride
                y_offset = i * self.stride
                
                # Ensure we don't go out of bounds
                window_width = min(self.tile_size, self.width - x_offset)
                window_height = min(self.tile_size, self.height - y_offset)
                
                # Create window
                window = Window(x_offset, y_offset, window_width, window_height)
                
                # Read tile data (RGB bands)
                try:
                    tile_data = self.dataset.read(window=window)
                    
                    # Skip if too small
                    if window_width < self.tile_size // 2 or window_height < self.tile_size // 2:
                        progress_bar.update(1)
                        continue
                    
                    # Check for nodata
                    if self._is_mostly_nodata(tile_data):
                        progress_bar.update(1)
                        continue
                    
                    # Convert to HWC format for saving
                    if tile_data.shape[0] <= 4:  # CHW format
                        tile_data = np.transpose(tile_data, (1, 2, 0))
                    
                    # Take only RGB channels
                    if tile_data.shape[2] > 3:
                        tile_data = tile_data[:, :, :3]
                    
                    # Pad to tile_size if needed
                    if window_width < self.tile_size or window_height < self.tile_size:
                        padded = np.zeros((self.tile_size, self.tile_size, 3), dtype=tile_data.dtype)
                        padded[:window_height, :window_width, :] = tile_data
                        tile_data = padded
                    
                    # Save tile
                    tile_filename = f"tile_{tile_id:06d}.png"
                    tile_path = output_dir / tile_filename
                    
                    # Save as PNG
                    import cv2
                    cv2.imwrite(str(tile_path), cv2.cvtColor(tile_data, cv2.COLOR_RGB2BGR))
                    
                    # Get geographic coordinates of tile center
                    center_x = x_offset + window_width // 2
                    center_y = y_offset + window_height // 2
                    geo_x, geo_y = rasterio.transform.xy(
                        self.transform,
                        center_y,
                        center_x
                    )
                    
                    # Store metadata
                    metadata = {
                        'tile_id': tile_id,
                        'tile_path': tile_filename,
                        'pixel_x': x_offset,
                        'pixel_y': y_offset,
                        'width': window_width,
                        'height': window_height,
                        'geo_x': geo_x,
                        'geo_y': geo_y,
                        'crs': str(self.crs)
                    }
                    
                    tiles_metadata.append(metadata)
                    tile_id += 1
                    
                except Exception as e:
                    print(f"Error processing tile at ({x_offset}, {y_offset}): {e}")
                
                progress_bar.update(1)
        
        progress_bar.close()
        
        print(f"Generated {len(tiles_metadata)} valid tiles")
        
        # Save metadata to CSV
        if metadata_csv:
            df = pd.DataFrame(tiles_metadata)
            df.to_csv(metadata_csv, index=False)
            print(f"Saved metadata to {metadata_csv}")
        
        return tiles_metadata
    
    def _is_mostly_nodata(self, tile: np.ndarray) -> bool:
        """
        Check if tile is mostly nodata (black or white)
        
        Args:
            tile: Tile array (C, H, W) or (H, W, C)
            
        Returns:
            True if mostly nodata
        """
        # Check for black pixels (0, 0, 0)
        if tile.shape[0] <= 4:  # CHW format
            tile = np.transpose(tile, (1, 2, 0))
        
        # Calculate percentage of black and white pixels
        black_pixels = np.all(tile < 10, axis=-1).sum()
        white_pixels = np.all(tile > 245, axis=-1).sum()
        
        total_pixels = tile.shape[0] * tile.shape[1]
        nodata_ratio = (black_pixels + white_pixels) / total_pixels
        
        return nodata_ratio > self.skip_nodata_threshold
    
    def get_tile_bounds(self, tile_metadata: Dict) -> Tuple[float, float, float, float]:
        """
        Get geographic bounds of a tile
        
        Args:
            tile_metadata: Tile metadata dictionary
            
        Returns:
            (min_x, min_y, max_x, max_y) in geographic coordinates
        """
        pixel_x = tile_metadata['pixel_x']
        pixel_y = tile_metadata['pixel_y']
        width = tile_metadata['width']
        height = tile_metadata['height']
        
        # Top-left corner
        min_x, max_y = rasterio.transform.xy(self.transform, pixel_y, pixel_x)
        
        # Bottom-right corner
        max_x, min_y = rasterio.transform.xy(
            self.transform,
            pixel_y + height,
            pixel_x + width
        )
        
        return (min_x, min_y, max_x, max_y)
    
    def close(self):
        """Close the rasterio dataset"""
        self.dataset.close()
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


def process_drone_imagery(
    geotiff_path: Path,
    output_dir: Path,
    tile_size: int = 512,
    overlap: int = 64
) -> Tuple[Path, Path]:
    """
    High-level function to process drone imagery
    
    Args:
        geotiff_path: Path to input GeoTIFF
        output_dir: Output directory for tiles
        tile_size: Tile size in pixels
        overlap: Overlap between tiles
        
    Returns:
        Tuple of (tiles_directory, metadata_csv_path)
    """
    output_dir = Path(output_dir)
    tiles_dir = output_dir / 'tiles'
    metadata_csv = output_dir / 'tiles_metadata.csv'
    
    # Create tiler
    with GeoTIFFTiler(geotiff_path, tile_size=tile_size, overlap=overlap) as tiler:
        # Generate tiles
        tiler.generate_tiles(output_dir=tiles_dir, metadata_csv=metadata_csv)
    
    return tiles_dir, metadata_csv


if __name__ == "__main__":
    print("GeoTIFF Tiler module loaded")
    print("\nUsage example:")
    print("""
from src.geospatial.tiler import GeoTIFFTiler, process_drone_imagery

# Option 1: Using context manager
with GeoTIFFTiler('path/to/orthomosaic.tif', tile_size=512, overlap=64) as tiler:
    tiles_metadata = tiler.generate_tiles(
        output_dir='data/drone_imagery/tiles',
        metadata_csv='data/drone_imagery/metadata.csv'
    )

# Option 2: Using helper function
tiles_dir, metadata_csv = process_drone_imagery(
    geotiff_path='path/to/orthomosaic.tif',
    output_dir='data/drone_imagery',
    tile_size=512,
    overlap=64
)
    """)
