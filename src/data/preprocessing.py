"""
Image preprocessing utilities for wheat disease detection
"""
import cv2
import numpy as np
from typing import Tuple, Optional
from pathlib import Path


def remove_background_grabcut(
    image: np.ndarray,
    iterations: int = 5
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Remove background using GrabCut algorithm
    
    Args:
        image: Input RGB image
        iterations: Number of GrabCut iterations
        
    Returns:
        Tuple of (foreground image, mask)
    """
    mask = np.zeros(image.shape[:2], np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    
    # Define rectangle around the leaf (assuming centered)
    height, width = image.shape[:2]
    rect = (int(width * 0.1), int(height * 0.1), 
            int(width * 0.8), int(height * 0.8))
    
    cv2.grabCut(image, mask, rect, bgd_model, fgd_model, iterations, cv2.GC_INIT_WITH_RECT)
    
    # Create mask where sure and probable foreground is set to 1
    mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')
    
    # Apply mask to image
    foreground = image * mask2[:, :, np.newaxis]
    
    return foreground, mask2


def segment_leaf_hsv(
    image: np.ndarray,
    lower_green: Tuple[int, int, int] = (25, 40, 40),
    upper_green: Tuple[int, int, int] = (90, 255, 255)
) -> np.ndarray:
    """
    Segment leaf regions using HSV color space
    
    Args:
        image: Input RGB image
        lower_green: Lower HSV threshold for green
        upper_green: Upper HSV threshold for green
        
    Returns:
        Binary mask of leaf regions
    """
    # Convert to HSV
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    
    # Create mask for green regions
    mask = cv2.inRange(hsv, lower_green, upper_green)
    
    # Morphological operations to clean up mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    
    return mask


def apply_clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8)
) -> np.ndarray:
    """
    Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
    
    Args:
        image: Input RGB image
        clip_limit: Threshold for contrast limiting
        tile_grid_size: Size of grid for histogram equalization
        
    Returns:
        Enhanced image
    """
    # Convert to LAB color space
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    
    # Apply CLAHE to L channel
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    
    # Convert back to RGB
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    
    return enhanced


def extract_leaf_roi(
    image: np.ndarray,
    mask: np.ndarray,
    padding: int = 10
) -> Optional[np.ndarray]:
    """
    Extract Region of Interest (ROI) based on leaf mask
    
    Args:
        image: Input RGB image
        mask: Binary mask of leaf regions
        padding: Padding around bounding box
        
    Returns:
        Cropped leaf ROI or None if no contours found
    """
    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return None
    
    # Get largest contour (main leaf)
    largest_contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest_contour)
    
    # Add padding
    height, width = image.shape[:2]
    x = max(0, x - padding)
    y = max(0, y - padding)
    w = min(width - x, w + 2 * padding)
    h = min(height - y, h + 2 * padding)
    
    # Extract ROI
    roi = image[y:y+h, x:x+w]
    
    return roi


def preprocess_image(
    image_path: Path,
    target_size: Tuple[int, int] = (224, 224),
    apply_background_removal: bool = True,
    apply_enhancement: bool = True
) -> np.ndarray:
    """
    Complete preprocessing pipeline for a single image
    
    Args:
        image_path: Path to input image
        target_size: Target size for resizing
        apply_background_removal: Whether to remove background
        apply_enhancement: Whether to apply CLAHE
        
    Returns:
        Preprocessed image as numpy array
    """
    # Read image
    image = cv2.imread(str(image_path))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    if apply_background_removal:
        # Segment leaf
        mask = segment_leaf_hsv(image)
        
        # Extract ROI
        roi = extract_leaf_roi(image, mask)
        if roi is not None:
            image = roi
    
    if apply_enhancement:
        # Apply CLAHE
        image = apply_clahe(image)
    
    # Resize to target size
    image = cv2.resize(image, target_size, interpolation=cv2.INTER_LANCZOS4)
    
    return image


def normalize_image(
    image: np.ndarray,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
) -> np.ndarray:
    """
    Normalize image using ImageNet statistics
    
    Args:
        image: Input image (0-255 range)
        mean: Mean values for each channel
        std: Standard deviation for each channel
        
    Returns:
        Normalized image
    """
    image = image.astype(np.float32) / 255.0
    image = (image - mean) / std
    return image


if __name__ == "__main__":
    # Example usage
    import matplotlib.pyplot as plt
    
    # Test preprocessing (with dummy image path)
    test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    # Apply CLAHE
    enhanced = apply_clahe(test_image)
    
    # Create dummy mask
    mask = segment_leaf_hsv(test_image)
    
    print("Preprocessing utilities loaded successfully")
    print(f"Test image shape: {test_image.shape}")
    print(f"Enhanced image shape: {enhanced.shape}")
    print(f"Mask shape: {mask.shape}")
