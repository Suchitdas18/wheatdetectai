"""
Data augmentation pipeline using Albumentations
"""
import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np
from typing import Dict, Any


def get_train_transforms(
    image_size: int = 224,
    rotation_limit: int = 30,
    brightness_limit: float = 0.2,
    saturation_limit: float = 0.15,
    strong_augmentation: bool = False
) -> A.Compose:
    """
    Get training augmentation pipeline
    
    Args:
        image_size: Target image size
        rotation_limit: Maximum rotation angle
        brightness_limit: Brightness adjustment range
        saturation_limit: Saturation adjustment range
        strong_augmentation: Enable advanced augmentations
        
    Returns:
        Albumentations compose object
    """
    transforms_list = [
        # Geometric transforms
        A.RandomRotate90(p=0.5),
        A.Rotate(limit=rotation_limit, p=0.7),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.1,
            scale_limit=0.2,
            rotate_limit=rotation_limit,
            border_mode=0,
            p=0.7
        ),
        
        # Cropping
        A.RandomResizedCrop(
            height=image_size,
            width=image_size,
            scale=(0.8, 1.0),
            ratio=(0.9, 1.1),
            p=0.8
        ),
        
        # Color augmentations
        A.ColorJitter(
            brightness=brightness_limit,
            contrast=0.2,
            saturation=saturation_limit,
            hue=0.1,
            p=0.7
        ),
        A.RGBShift(r_shift_limit=15, g_shift_limit=15, b_shift_limit=15, p=0.5),
    ]
    
    if strong_augmentation:
        # Advanced augmentations for better generalization
        transforms_list.extend([
            A.OneOf([
                A.GaussNoise(var_limit=(10.0, 50.0), p=1.0),
                A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=1.0),
            ], p=0.3),
            
            A.OneOf([
                A.MotionBlur(blur_limit=3, p=1.0),
                A.GaussianBlur(blur_limit=3, p=1.0),
                A.Defocus(radius=(1, 3), alias_blur=(0.1, 0.5), p=1.0),
            ], p=0.3),
            
            A.OneOf([
                A.OpticalDistortion(distort_limit=0.1, p=1.0),
                A.GridDistortion(num_steps=5, distort_limit=0.1, p=1.0),
                A.ElasticTransform(alpha=1, sigma=50, alpha_affine=50, p=1.0),
            ], p=0.2),
            
            A.CoarseDropout(
                max_holes=8,
                max_height=image_size // 8,
                max_width=image_size // 8,
                min_holes=1,
                min_height=image_size // 16,
                min_width=image_size // 16,
                fill_value=0,
                p=0.3
            ),
        ])
    
    # Final transforms (always applied)
    transforms_list.extend([
        A.Resize(height=image_size, width=image_size, always_apply=True),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            always_apply=True
        ),
        ToTensorV2(always_apply=True)
    ])
    
    return A.Compose(transforms_list)


def get_val_transforms(image_size: int = 224) -> A.Compose:
    """
    Get validation/test augmentation pipeline (minimal augmentation)
    
    Args:
        image_size: Target image size
        
    Returns:
        Albumentations compose object
    """
    return A.Compose([
        A.Resize(height=image_size, width=image_size, always_apply=True),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            always_apply=True
        ),
        ToTensorV2(always_apply=True)
    ])


def get_tta_transforms(image_size: int = 224) -> list:
    """
    Get Test-Time Augmentation (TTA) transforms
    
    Args:
        image_size: Target image size
        
    Returns:
        List of augmentation pipelines for TTA
    """
    base_transform = [
        A.Resize(height=image_size, width=image_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ]
    
    tta_transforms = [
        # Original
        A.Compose(base_transform),
        
        # Horizontal flip
        A.Compose([A.HorizontalFlip(p=1.0)] + base_transform),
        
        # Vertical flip
        A.Compose([A.VerticalFlip(p=1.0)] + base_transform),
        
        # Rotate 90
        A.Compose([A.Rotate(limit=90, p=1.0)] + base_transform),
        
        # Brightness adjustment
        A.Compose([A.ColorJitter(brightness=0.1, p=1.0)] + base_transform),
    ]
    
    return tta_transforms


class CustomAugmentation:
    """Custom augmentation class for specific use cases"""
    
    @staticmethod
    def leaf_spot_augmentation(image_size: int = 224) -> A.Compose:
        """
        Specialized augmentation for small lesion detection
        Emphasizes local features while maintaining spatial relationships
        """
        return A.Compose([
            # Focus on local details
            A.RandomResizedCrop(
                height=image_size,
                width=image_size,
                scale=(0.9, 1.0),  # Less aggressive cropping
                ratio=(0.95, 1.05),
                p=0.9
            ),
            
            # Enhance contrast for better lesion visibility
            A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.8),
            
            # Subtle rotations (real-world camera angles)
            A.Rotate(limit=15, p=0.7),
            A.HorizontalFlip(p=0.5),
            
            # Color variations (disease progression stages)
            A.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.05, p=0.6),
            
            # Simulate different lighting conditions
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            
            # Normalize and convert to tensor
            A.Resize(height=image_size, width=image_size),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])


def visualize_augmentation(image: np.ndarray, num_samples: int = 5) -> None:
    """
    Visualize augmentation examples
    
    Args:
        image: Input image (H, W, C)
        num_samples: Number of augmented samples to generate
    """
    import matplotlib.pyplot as plt
    
    transform = get_train_transforms()
    
    fig, axes = plt.subplots(1, num_samples + 1, figsize=(15, 3))
    
    # Original image
    axes[0].imshow(image)
    axes[0].set_title("Original")
    axes[0].axis('off')
    
    # Augmented samples
    for i in range(num_samples):
        augmented = transform(image=image)['image']
        
        # Convert tensor back to numpy for visualization
        if isinstance(augmented, np.ndarray):
            img_display = augmented
        else:
            img_display = augmented.permute(1, 2, 0).numpy()
            # Denormalize
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            img_display = std * img_display + mean
            img_display = np.clip(img_display, 0, 1)
        
        axes[i + 1].imshow(img_display)
        axes[i + 1].set_title(f"Augmented {i+1}")
        axes[i + 1].axis('off')
    
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # Test augmentation pipeline
    print("Train transforms:")
    train_transform = get_train_transforms(image_size=224, strong_augmentation=True)
    print(train_transform)
    
    print("\nValidation transforms:")
    val_transform = get_val_transforms(image_size=224)
    print(val_transform)
    
    print("\nTTA transforms count:", len(get_tta_transforms()))
    
    # Test with dummy image
    dummy_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    augmented = train_transform(image=dummy_image)
    print(f"\nAugmented output type: {type(augmented['image'])}")
    print(f"Augmented output shape: {augmented['image'].shape}")
