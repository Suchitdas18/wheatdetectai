"""
PyTorch Dataset class for wheat disease detection
"""
import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Callable, Tuple, List
import albumentations as A
from sklearn.model_selection import train_test_split

from .augmentation import get_train_transforms, get_val_transforms
from .preprocessing import preprocess_image


class WheatDiseaseDataset(Dataset):
    """
    PyTorch Dataset for wheat disease images
    
    Args:
        data_dir: Root directory containing images
        annotations_file: CSV file with columns [image_path, label, split]
        split: Dataset split ('train', 'val', 'test')
        transform: Albumentations transform pipeline
        preprocess: Whether to apply preprocessing
        image_size: Target image size
    """
    
    def __init__(
        self,
        data_dir: Path,
        annotations_file: Path,
        split: str = 'train',
        transform: Optional[A.Compose] = None,
        preprocess: bool = True,
        image_size: int = 224
    ):
        self.data_dir = Path(data_dir)
        self.split = split
        self.preprocess = preprocess
        self.image_size = image_size
        
        # Load annotations
        self.df = pd.read_csv(annotations_file)
        self.df = self.df[self.df['split'] == split].reset_index(drop=True)
        
        # Set default transform if none provided
        if transform is None:
            if split == 'train':
                self.transform = get_train_transforms(image_size=image_size)
            else:
                self.transform = get_val_transforms(image_size=image_size)
        else:
            self.transform = transform
        
        # Create label mapping
        self.class_names = sorted(self.df['label'].unique())
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        self.idx_to_class = {idx: name for name, idx in self.class_to_idx.items()}
        
        # Class weights for imbalanced dataset
        self.class_weights = self._compute_class_weights()
        
    def __len__(self) -> int:
        return len(self.df)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Get item by index
        
        Returns:
            Tuple of (image_tensor, label_idx)
        """
        row = self.df.iloc[idx]
        
        # Load image
        image_path = self.data_dir / row['image_path']
        image = cv2.imread(str(image_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Apply preprocessing if enabled
        if self.preprocess:
            try:
                image = preprocess_image(
                    image_path,
                    target_size=(self.image_size, self.image_size),
                    apply_background_removal=False,  # Can be slow
                    apply_enhancement=True
                )
            except Exception as e:
                # Fallback to basic resize
                image = cv2.resize(image, (self.image_size, self.image_size))
        
        # Apply augmentation
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']
        
        # Get label
        label = self.class_to_idx[row['label']]
        
        return image, label
    
    def _compute_class_weights(self) -> torch.Tensor:
        """Compute class weights for imbalanced dataset"""
        class_counts = self.df['label'].value_counts()
        total_samples = len(self.df)
        
        weights = []
        for class_name in self.class_names:
            count = class_counts.get(class_name, 1)
            weight = total_samples / (len(self.class_names) * count)
            weights.append(weight)
        
        return torch.FloatTensor(weights)
    
    def get_class_distribution(self) -> dict:
        """Get class distribution statistics"""
        return self.df['label'].value_counts().to_dict()


class DroneImageryDataset(Dataset):
    """
    Dataset for drone imagery tiles
    
    Args:
        tiles_dir: Directory containing image tiles
        metadata_file: CSV with tile metadata [tile_path, geo_x, geo_y]
        transform: Albumentations transform
    """
    
    def __init__(
        self,
        tiles_dir: Path,
        metadata_file: Path,
        transform: Optional[A.Compose] = None,
        image_size: int = 512
    ):
        self.tiles_dir = Path(tiles_dir)
        self.df = pd.read_csv(metadata_file)
        
        if transform is None:
            self.transform = get_val_transforms(image_size=image_size)
        else:
            self.transform = transform
    
    def __len__(self) -> int:
        return len(self.df)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, dict]:
        """
        Returns:
            Tuple of (image_tensor, metadata_dict)
        """
        row = self.df.iloc[idx]
        
        # Load tile
        tile_path = self.tiles_dir / row['tile_path']
        image = cv2.imread(str(tile_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Apply transform
        if self.transform:
            image = self.transform(image=image)['image']
        
        # Metadata
        metadata = {
            'tile_id': row.get('tile_id', idx),
            'geo_x': row.get('geo_x', 0.0),
            'geo_y': row.get('geo_y', 0.0),
            'tile_path': str(tile_path)
        }
        
        return image, metadata


def create_annotation_file(
    data_dir: Path,
    output_file: Path,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42
) -> None:
    """
    Create annotations CSV from directory structure
    
    Expected structure:
    data_dir/
        class_1/
            image1.jpg
            image2.jpg
        class_2/
            image3.jpg
            ...
    
    Args:
        data_dir: Root directory
        output_file: Output CSV path
        train_ratio: Training set ratio
        val_ratio: Validation set ratio
        test_ratio: Test set ratio
        random_seed: Random seed for reproducibility
    """
    data_dir = Path(data_dir)
    records = []
    
    # Scan directory structure
    for class_dir in data_dir.iterdir():
        if not class_dir.is_dir():
            continue
        
        class_name = class_dir.name
        
        for image_path in class_dir.glob('*.jpg') + class_dir.glob('*.png'):
            relative_path = image_path.relative_to(data_dir)
            records.append({
                'image_path': str(relative_path),
                'label': class_name
            })
    
    # Create DataFrame
    df = pd.DataFrame(records)
    
    # Split dataset
    train_df, temp_df = train_test_split(
        df, test_size=(1 - train_ratio), stratify=df['label'], random_state=random_seed
    )
    
    val_size = val_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df, test_size=(1 - val_size), stratify=temp_df['label'], random_state=random_seed
    )
    
    # Add split column
    train_df['split'] = 'train'
    val_df['split'] = 'val'
    test_df['split'] = 'test'
    
    # Combine and save
    final_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    final_df.to_csv(output_file, index=False)
    
    print(f"Created annotations file: {output_file}")
    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    print("\nClass distribution:")
    print(final_df.groupby(['split', 'label']).size().unstack(fill_value=0))


def create_dataloaders(
    data_dir: Path,
    annotations_file: Path,
    batch_size: int = 32,
    num_workers: int = 4,
    image_size: int = 224,
    pin_memory: bool = True
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test dataloaders
    
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    # Create datasets
    train_dataset = WheatDiseaseDataset(
        data_dir=data_dir,
        annotations_file=annotations_file,
        split='train',
        image_size=image_size
    )
    
    val_dataset = WheatDiseaseDataset(
        data_dir=data_dir,
        annotations_file=annotations_file,
        split='val',
        image_size=image_size
    )
    
    test_dataset = WheatDiseaseDataset(
        data_dir=data_dir,
        annotations_file=annotations_file,
        split='test',
        image_size=image_size
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # Example usage
    from pathlib import Path
    
    # Dummy paths
    data_dir = Path("data/raw")
    annotations_file = Path("data/annotations/dataset.csv")
    
    print("WheatDiseaseDataset class loaded successfully")
    print("\nTo use:")
    print("1. Create annotations file: create_annotation_file(data_dir, annotations_file)")
    print("2. Create dataloaders: train_loader, val_loader, test_loader = create_dataloaders(...)")
    print("3. Iterate: for images, labels in train_loader: ...")
