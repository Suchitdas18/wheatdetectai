"""
Configuration management for WheatDetect AI
"""
import os
from pathlib import Path
from typing import List, Optional
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application settings with environment variable support"""
    
    # Project Paths
    PROJECT_ROOT: Path = Path(__file__).parent.parent.parent
    DATA_DIR: Path = PROJECT_ROOT / "data"
    MODELS_DIR: Path = PROJECT_ROOT / "models"
    LOGS_DIR: Path = PROJECT_ROOT / "logs"
    
    # Model Configuration
    MODEL_NAME: str = Field(default="mobilenet_v3", description="Model architecture to use")
    NUM_CLASSES: int = Field(default=8, description="Number of disease classes")
    IMAGE_SIZE: int = Field(default=224, description="Input image size")
    BATCH_SIZE: int = Field(default=32, description="Training batch size")
    NUM_WORKERS: int = Field(default=4, description="Data loader workers")
    
    # Training Configuration
    LEARNING_RATE: float = Field(default=1e-4, description="Initial learning rate")
    WEIGHT_DECAY: float = Field(default=1e-5, description="AdamW weight decay")
    MAX_EPOCHS: int = Field(default=50, description="Maximum training epochs")
    EARLY_STOPPING_PATIENCE: int = Field(default=10, description="Early stopping patience")
    
    # Augmentation
    AUGMENTATION_ENABLED: bool = Field(default=True, description="Enable data augmentation")
    ROTATION_LIMIT: int = Field(default=30, description="Random rotation degrees")
    BRIGHTNESS_LIMIT: float = Field(default=0.2, description="Brightness jitter")
    
    # Inference Configuration
    CONFIDENCE_THRESHOLD: float = Field(default=0.85, description="Minimum confidence for alerts")
    INFERENCE_DEVICE: str = Field(default="cuda", description="Device for inference (cuda/cpu)")
    TTA_ENABLED: bool = Field(default=False, description="Test-time augmentation")
    
    # Geospatial Configuration
    TILE_SIZE: int = Field(default=512, description="Tile size for large imagery")
    TILE_OVERLAP: int = Field(default=64, description="Overlap between tiles")
    SKIP_NODATA_THRESHOLD: float = Field(default=0.5, description="Skip tiles with >50% nodata")
    
    # API Configuration
    API_HOST: str = Field(default="0.0.0.0", description="API host")
    API_PORT: int = Field(default=8000, description="API port")
    API_WORKERS: int = Field(default=4, description="Number of Uvicorn workers")
    CORS_ORIGINS: List[str] = Field(default=["*"], description="CORS allowed origins")
    MAX_UPLOAD_SIZE: int = Field(default=50 * 1024 * 1024, description="Max upload size (bytes)")
    
    # Storage Configuration
    STORAGE_TYPE: str = Field(default="local", description="Storage backend (local/s3/minio)")
    S3_BUCKET: Optional[str] = Field(default=None, description="S3 bucket name")
    S3_ENDPOINT: Optional[str] = Field(default=None, description="S3 endpoint URL")
    S3_ACCESS_KEY: Optional[str] = Field(default=None, description="S3 access key")
    S3_SECRET_KEY: Optional[str] = Field(default=None, description="S3 secret key")
    
    # Database Configuration
    DATABASE_URL: str = Field(
        default="postgresql://wheat_user:wheat_pass@localhost:5432/wheatdetect",
        description="PostgreSQL connection string"
    )
    
    # Redis Configuration
    REDIS_URL: str = Field(default="redis://localhost:6379/0", description="Redis connection string")
    REDIS_CACHE_TTL: int = Field(default=3600, description="Cache TTL in seconds")
    
    # Celery Configuration
    CELERY_BROKER_URL: str = Field(default="redis://localhost:6379/1", description="Celery broker URL")
    CELERY_RESULT_BACKEND: str = Field(default="redis://localhost:6379/2", description="Celery result backend")
    
    # Logging
    LOG_LEVEL: str = Field(default="INFO", description="Logging level")
    LOG_FORMAT: str = Field(default="json", description="Log format (json/text)")
    
    # Disease Classes
    DISEASE_CLASSES: List[str] = Field(
        default=[
            "Healthy",
            "Yellow Rust (Stripe Rust)",
            "Brown Rust (Leaf Rust)",
            "Stem Rust",
            "Powdery Mildew",
            "Septoria Leaf Blotch",
            "Fusarium Head Blight",
            "Tan Spot"
        ],
        description="Disease class labels"
    )
    
    # Alert Configuration
    ALERT_ENABLED: bool = Field(default=True, description="Enable alert notifications")
    ALERT_EMAIL: Optional[str] = Field(default=None, description="Email for alerts")
    ALERT_SMS_ENABLED: bool = Field(default=False, description="Enable SMS alerts")
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = True


# Global settings instance
settings = Settings()


def create_directories():
    """Create necessary project directories"""
    directories = [
        settings.DATA_DIR / "raw",
        settings.DATA_DIR / "processed",
        settings.DATA_DIR / "annotations",
        settings.DATA_DIR / "drone_imagery",
        settings.MODELS_DIR / "checkpoints",
        settings.MODELS_DIR / "production",
        settings.MODELS_DIR / "onnx",
        settings.LOGS_DIR,
    ]
    
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
        

if __name__ == "__main__":
    # Create directories and display configuration
    create_directories()
    print("WheatDetect AI Configuration")
    print("=" * 50)
    print(f"Project Root: {settings.PROJECT_ROOT}")
    print(f"Model: {settings.MODEL_NAME}")
    print(f"Classes: {settings.NUM_CLASSES}")
    print(f"Image Size: {settings.IMAGE_SIZE}x{settings.IMAGE_SIZE}")
    print(f"Device: {settings.INFERENCE_DEVICE}")
    print(f"API: {settings.API_HOST}:{settings.API_PORT}")
    print("=" * 50)
