"""
Health check and monitoring endpoints
"""
from fastapi import APIRouter, Depends
from datetime import datetime
import psutil
import torch

from ..models import HealthResponse, ModelInfo
from ..dependencies import get_predictor


router = APIRouter(prefix="/health", tags=["monitoring"])


@router.get("/", response_model=HealthResponse)
async def health_check(predictor = Depends(get_predictor)):
    """
    Health check endpoint
    
    Returns system status and model availability
    """
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        model_loaded=predictor is not None,
        device=predictor.device if predictor else "unknown",
        timestamp=datetime.now()
    )


@router.get("/model", response_model=ModelInfo)
async def get_model_info(predictor = Depends(get_predictor)):
    """
    Get information about the loaded model
    
    Returns model architecture details and configuration
    """
    info = predictor.get_model_info()
    return ModelInfo(**info)


@router.get("/system")
async def get_system_info():
    """
    Get system resource utilization
    
    Returns CPU, memory, and GPU usage information
    """
    # CPU info
    cpu_percent = psutil.cpu_percent(interval=1)
    cpu_count = psutil.cpu_count()
    
    # Memory info
    memory = psutil.virtual_memory()
    memory_info = {
        'total_gb': round(memory.total / (1024**3), 2),
        'available_gb': round(memory.available / (1024**3), 2),
        'used_gb': round(memory.used / (1024**3), 2),
        'percent': memory.percent
    }
    
    # GPU info (if available)
    gpu_info = {}
    if torch.cuda.is_available():
        gpu_info = {
            'available': True,
            'device_count': torch.cuda.device_count(),
            'current_device': torch.cuda.current_device(),
            'device_name': torch.cuda.get_device_name(0),
            'memory_allocated_gb': round(torch.cuda.memory_allocated(0) / (1024**3), 2),
            'memory_reserved_gb': round(torch.cuda.memory_reserved(0) / (1024**3), 2)
        }
    else:
        gpu_info = {'available': False}
    
    return {
        'cpu': {
            'percent': cpu_percent,
            'count': cpu_count
        },
        'memory': memory_info,
        'gpu': gpu_info,
        'timestamp': datetime.now()
    }
