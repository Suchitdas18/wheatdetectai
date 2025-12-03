"""
WheatDetect AI - Early Detection of Wheat Diseases
A comprehensive AI/ML system for disease detection using computer vision
"""

__version__ = "1.0.0"
__author__ = "WheatDetect AI Team"
__description__ = "AI-powered early detection of wheat diseases"

from . import data
from . import models
from . import training
from . import inference
from . import geospatial
from . import utils

__all__ = [
    'data',
    'models',
    'training',
    'inference',
    'geospatial',
    'utils',
]
