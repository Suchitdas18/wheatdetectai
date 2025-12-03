"""
Main FastAPI application
"""
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
import time
from pathlib import Path

from .routes import inference, health
from ..src.utils.config import settings
from ..src.utils.logger import setup_logger


# Setup logger
logger = setup_logger('api', log_level=settings.LOG_LEVEL)


# Create FastAPI app
app = FastAPI(
    title="WheatDetect AI API",
    description="AI-powered wheat disease detection system using computer vision",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)


# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request logging middleware
@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log all API requests with timing"""
    start_time = time.time()
    
    # Process request
    response = await call_next(request)
    
    # Calculate processing time
    process_time = (time.time() - start_time) * 1000
    
    # Log request
    logger.info(
        f"{request.method} {request.url.path} - "
        f"Status: {response.status_code} - "
        f"Time: {process_time:.2f}ms"
    )
    
    # Add custom header with processing time
    response.headers["X-Process-Time"] = str(process_time)
    
    return response


# Exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Global exception handler"""
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    
    return JSONResponse(
        status_code=500,
        content={
            "detail": "Internal server error",
            "error": str(exc)
        }
    )


# Include routers
app.include_router(inference.router)
app.include_router(health.router)


# Root endpoint
@app.get("/", tags=["root"])
async def root():
    """
    Root endpoint with API information
    """
    return {
        "name": "WheatDetect AI API",
        "version": "1.0.0",
        "description": "AI-powered early detection of wheat diseases",
        "endpoints": {
            "docs": "/docs",
            "health": "/health",
            "predict": "/predict/image",
            "batch_predict": "/predict/batch",
            "model_info": "/health/model",
            "system_info": "/health/system"
        },
        "status": "active"
    }


# Startup event
@app.on_event("startup")
async def startup_event():
    """Initialize services on startup"""
    logger.info("Starting WheatDetect AI API...")
    logger.info(f"Environment: {settings.PROJECT_ROOT}")
    logger.info(f"Device: {settings.INFERENCE_DEVICE}")
    
    # Pre-load model
    try:
        from .dependencies import get_predictor
        predictor = get_predictor()
        logger.info("Model loaded successfully")
        model_info = predictor.get_model_info()
        logger.info(f"Classes: {len(model_info['class_names'])}")
        logger.info(f"Parameters: {model_info['total_parameters']:,}")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        logger.warning("API started but model is not available")


# Shutdown event
@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    logger.info("Shutting down WheatDetect AI API...")


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "api.main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=True,
        log_level=settings.LOG_LEVEL.lower()
    )
