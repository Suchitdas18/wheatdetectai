"""
Pydantic models for API request/response validation
"""
from pydantic import BaseModel, Field, HttpUrl
from typing import List, Dict, Optional
from datetime import datetime


class PredictionRequest(BaseModel):
    """Request model for single image prediction"""
    use_tta: bool = Field(default=False, description="Use Test-Time Augmentation")
    return_probabilities: bool = Field(default=True, description="Return class probabilities")
    preprocess: bool = Field(default=True, description="Apply preprocessing")


class ClassProbability(BaseModel):
    """Individual class probability"""
    class_name: str
    probability: float = Field(ge=0.0, le=1.0)


class PredictionResponse(BaseModel):
    """Response model for prediction results"""
    predicted_class: int = Field(ge=0, description="Predicted class index")
    predicted_label: str = Field(description="Predicted class name")
    confidence: float = Field(ge=0.0, le=1.0, description="Prediction confidence")
    is_diseased: bool = Field(description="Whether disease is detected")
    meets_threshold: bool = Field(description="Whether confidence meets threshold")
    probabilities: Optional[List[float]] = Field(default=None, description="All class probabilities")
    class_probabilities: Optional[Dict[str, float]] = Field(default=None, description="Class probabilities dict")
    processing_time_ms: Optional[float] = Field(default=None, description="Processing time in milliseconds")


class DroneProcessingRequest(BaseModel):
    """Request model for drone imagery processing"""
    tile_size: int = Field(default=512, ge=256, le=1024, description="Tile size in pixels")
    overlap: int = Field(default=64, ge=0, le=256, description="Overlap between tiles")
    batch_size: int = Field(default=32, ge=1, le=128, description="Batch size for inference")
    generate_heatmap: bool = Field(default=True, description="Generate disease heatmaps")


class DroneProcessingResponse(BaseModel):
    """Response model for drone processing results"""
    task_id: str = Field(description="Async task ID")
    status: str = Field(description="Task status")
    message: str = Field(description="Status message")


class TaskStatus(BaseModel):
    """Task status model"""
    task_id: str
    status: str = Field(description="pending|processing|completed|failed")
    progress: float = Field(ge=0.0, le=100.0, description="Progress percentage")
    result: Optional[Dict] = Field(default=None, description="Task result if completed")
    error: Optional[str] = Field(default=None, description="Error message if failed")
    created_at: datetime
    updated_at: datetime


class HealthResponse(BaseModel):
    """Health check response"""
    status: str = Field(description="Service status")
    version: str = Field(description="API version")
    model_loaded: bool = Field(description="Whether model is loaded")
    device: str = Field(description="Inference device")
    timestamp: datetime


class ModelInfo(BaseModel):
    """Model information response"""
    num_classes: int
    class_names: List[str]
    image_size: int
    total_parameters: int
    trainable_parameters: int
    device: str
    use_tta: bool
    confidence_threshold: float


class BatchPredictionRequest(BaseModel):
    """Request model for batch prediction"""
    batch_size: int = Field(default=16, ge=1, le=64)
    return_probabilities: bool = Field(default=False)


class Statistics(BaseModel):
    """Prediction statistics"""
    total_predictions: int
    diseased_count: int
    diseased_percentage: float
    class_distribution: Dict[str, int]
    average_confidence: float


class AlertConfig(BaseModel):
    """Alert configuration"""
    enabled: bool = Field(default=True)
    confidence_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    email: Optional[str] = Field(default=None)
    sms_enabled: bool = Field(default=False)
    disease_classes: List[str] = Field(default_factory=list, description="Classes to alert on")


class Alert(BaseModel):
    """Disease alert model"""
    alert_id: str
    disease_class: str
    confidence: float
    location: Optional[Dict[str, float]] = Field(default=None, description="GPS coordinates")
    timestamp: datetime
    severity: str = Field(description="low|medium|high")
    message: str
    recommendations: List[str]
