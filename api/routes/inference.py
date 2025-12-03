"""
FastAPI inference endpoint routes
"""
from fastapi import APIRouter, File, UploadFile, HTTPException, Depends
from fastapi.responses import JSONResponse
import numpy as np
import cv2
import time
from pathlib import Path
import tempfile
from typing import List

from ..models import PredictionRequest, PredictionResponse, BatchPredictionRequest
from ..dependencies import get_predictor


router = APIRouter(prefix="/predict", tags=["inference"])


@router.post("/image", response_model=PredictionResponse)
async def predict_image(
    file: UploadFile = File(..., description="Image file to classify"),
    use_tta: bool = False,
    return_probabilities: bool = True,
    predictor = Depends(get_predictor)
):
    """
    Predict disease class for a single uploaded image
    
    - **file**: Image file (JPEG, PNG)
    - **use_tta**: Enable Test-Time Augmentation for better accuracy
    - **return_probabilities**: Include probability distribution in response
    
    Returns prediction with confidence score and disease classification
    """
    try:
        # Read uploaded file
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        if image is None:
            raise HTTPException(status_code=400, detail="Invalid image file")
        
        # Measure prediction time
        start_time = time.time()
        
        # Get prediction
        result = predictor.predict(
            image=image,
            return_probabilities=return_probabilities
        )
        
        processing_time = (time.time() - start_time) * 1000  # Convert to ms
        result['processing_time_ms'] = processing_time
        
        return PredictionResponse(**result)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@router.post("/batch", response_model=List[PredictionResponse])
async def predict_batch(
    files: List[UploadFile] = File(..., description="Multiple image files"),
    batch_size: int = 16,
    return_probabilities: bool = False,
    predictor = Depends(get_predictor)
):
    """
    Predict disease classes for multiple images
    
    - **files**: List of image files
    - **batch_size**: Batch size for processing
    - **return_probabilities**: Include probabilities in response
    
    Returns list of predictions for all images
    """
    if len(files) > 100:
        raise HTTPException(
            status_code=400,
            detail="Maximum 100 images allowed per batch"
        )
    
    try:
        results = []
        
        for file in files:
            # Read image
            contents = await file.read()
            nparr = np.frombuffer(contents, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            if image is None:
                results.append({
                    'predicted_class': -1,
                    'predicted_label': 'Invalid',
                    'confidence': 0.0,
                    'is_diseased': False,
                    'meets_threshold': False
                })
                continue
            
            # Predict
            start_time = time.time()
            result = predictor.predict(
                image=image,
                return_probabilities=return_probabilities
            )
            processing_time = (time.time() - start_time) * 1000
            result['processing_time_ms'] = processing_time
            
            results.append(PredictionResponse(**result))
        
        return results
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")


@router.post("/url")
async def predict_from_url(
    image_url: str,
    use_tta: bool = False,
    return_probabilities: bool = True,
    predictor = Depends(get_predictor)
):
    """
    Predict disease class from image URL
    
    - **image_url**: URL of the image to analyze
    - **use_tta**: Enable Test-Time Augmentation
    - **return_probabilities**: Include probabilities
    
    Returns prediction results
    """
    try:
        import urllib.request
        
        # Download image
        with urllib.request.urlopen(image_url) as url:
            image_data = url.read()
        
        nparr = np.frombuffer(image_data, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        if image is None:
            raise HTTPException(status_code=400, detail="Failed to load image from URL")
        
        # Predict
        start_time = time.time()
        result = predictor.predict(
            image=image,
            return_probabilities=return_probabilities
        )
        processing_time = (time.time() - start_time) * 1000
        result['processing_time_ms'] = processing_time
        
        return PredictionResponse(**result)
        
    except urllib.error.URLError:
        raise HTTPException(status_code=400, detail="Invalid or inaccessible URL")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
