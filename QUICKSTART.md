# 🚀 WheatDetect AI - Quick Start Guide

## Get Up and Running in 10 Minutes

### Step 1: Install Dependencies (2 minutes)

```bash
# Activate virtual environment (create one if needed)
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Install packages
pip install -r requirements.txt
```

### Step 2: Create Project Structure (30 seconds)

```bash
python -c "from src.utils.config import create_directories; create_directories()"
```

### Step 3: Download Sample Dataset (Optional - 5 minutes)

You have two options:

**Option A: Use PlantVillage Dataset**
```bash
# Download from Kaggle or PlantVillage website
# Organize images into folders by disease class
```

**Option B: Use Your Own Images**
```
Create this structure:
data/raw/
  ├── Healthy/
  │   ├── img001.jpg
  │   └── img002.jpg
  ├── Yellow_Rust/
  │   └── img003.jpg
  └── [Other diseases]/
```

### Step 4: Create Annotations (30 seconds)

```python
from src.data import create_annotation_file
from pathlib import Path

create_annotation_file(
    data_dir=Path('data/raw'),
    output_file=Path('data/annotations/dataset.csv'),
    train_ratio=0.7,
    val_ratio=0.15,
    test_ratio=0.15
)
```

### Step 5: Train Your First Model (Depends on GPU/Dataset size)

```bash
# Quick training with small dataset
python scripts/train.py \
    --model mobilenet_v3 \
    --data-dir data/raw \
    --annotations data/annotations/dataset.csv \
    --epochs 10 \
    --batch-size 16
```

**Expected Output:**
```
WheatDetect AI - Training Script
======================================================================
Model: mobilenet_v3
Image size: 224
Batch size: 16
Learning rate: 0.0001
Epochs: 10
...
Epoch 1/10 - Train Loss: 2.0453, Train Acc: 0.2340, Val Loss: 1.8234, Val Acc: 0.3456
...
Training completed!
Best validation accuracy: 0.8523
```

### Step 6: Run Inference on Test Image

```bash
python scripts/predict.py \
    --image path/to/test_image.jpg \
    --model-path models/checkpoints/best_model_epoch_10.pth \
    --model-type mobilenet_v3 \
    --visualize
```

**Expected Output:**
```
======================================================================
PREDICTION RESULT
======================================================================

🌾 Predicted Disease: Yellow Rust (Stripe Rust)
📊 Confidence: 87.45%
🚨 Disease Detected: Yes
✓ Meets Threshold: Yes

📈 Class Probabilities:
----------------------------------------------------------------------
  Healthy                   3.21% ▌
  Yellow Rust              87.45% ████████████████████████████████████████████
  Brown Rust                5.32% ██
  ...

⏱️ Processing Time: 45.23ms
======================================================================

⚠️ RECOMMENDATIONS:
----------------------------------------------------------------------
  1. Apply fungicide (triazoles or strobilurins)
  2. Monitor weather conditions (cool, wet conditions favor spread)
  3. Remove infected plants if early detection
======================================================================
```

### Step 7: Start API Server

```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

**Access the API:**
- Interactive Docs: http://localhost:8000/docs
- Health Check: http://localhost:8000/health
- API Root: http://localhost:8000/

### Step 8: Test API with cURL

```bash
# Test prediction endpoint
curl -X POST "http://localhost:8000/predict/image" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@test_image.jpg"
```

---

## 🎯 What to Do Next?

### For Experimentation:
1. **Try Different Models**:
   ```bash
   python scripts/train.py --model efficientnet_b3
   ```

2. **Experiment with Loss Functions**:
   ```bash
   python scripts/train.py --loss focal --gamma 2.0
   ```

3. **Enable Test-Time Augmentation**:
   ```python
   predictor = DiseasePredictor(model, class_names, use_tta=True)
   ```

### For Production Deployment:

1. **Train on Full Dataset** (recommended: 5000+ images):
   ```bash
   python scripts/train.py --epochs 50 --batch-size 32
   ```

2. **Export to ONNX** for production:
   ```python
   from src.inference import export_model_to_onnx
   export_model_to_onnx(model, 'model.onnx', image_size=224)
   ```

3. **Deploy API with Gunicorn**:
   ```bash
   gunicorn api.main:app -w 4 -k uvicorn.workers.UvicornWorker
   ```

4. **Set Up Database** (PostgreSQL + PostGIS):
   ```bash
   # Update DATABASE_URL in .env
   DATABASE_URL=postgresql://user:pass@localhost:5432/wheatdetect
   ```

### For Drone Imagery:

1. **Process GeoTIFF Orthomosaic**:
   ```python
   from src.geospatial import process_drone_imagery
   
   tiles_dir, metadata_csv = process_drone_imagery(
       geotiff_path='field_orthomosaic.tif',
       output_dir='data/drone_imagery',
       tile_size=512,
       overlap=64
   )
   ```

2. **Run Batch Predictions**:
   ```python
   from src.inference import BatchPredictor
   
   predictor = BatchPredictor(model, class_names, device='cuda')
   results_df = predictor.process_drone_imagery(
       original_geotiff='field_orthomosaic.tif',
       tiles_dir=tiles_dir,
       metadata_csv=metadata_csv,
       output_dir='outputs/drone_analysis',
       generate_heatmap=True
   )
   ```

3. **View Disease Heatmaps**:
   - Open GeoTIFF files in QGIS or ArcGIS
   - PNG visualizations in `outputs/drone_analysis/heatmaps/`

---

## 🔧 Troubleshooting

### Issue: CUDA Not Available
```python
# Solution: Use CPU instead
python scripts/train.py --device cpu
```

### Issue: Out of Memory
```python
# Solution: Reduce batch size
python scripts/train.py --batch-size 8
```

### Issue: Model Not Found
```bash
# Solution: Check model path exists
ls models/checkpoints/
# Or train a new model first
python scripts/train.py
```

### Issue: Import Errors
```bash
# Solution: Ensure project root is in PYTHONPATH
export PYTHONPATH="${PYTHONPATH}:${PWD}"  # Linux/Mac
set PYTHONPATH=%PYTHONPATH%;%CD%  # Windows
```

---

## 📚 Learn More

- **Full Documentation**: [README.md](README.md)
- **Technical Details**: [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md)
- **Project Overview**: [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md)
- **API Docs**: http://localhost:8000/docs (after starting server)

---

## 🎓 Example Workflows

### Workflow 1: Mobile App Integration
```python
# 1. Train lightweight model
python scripts/train.py --model mobilenet_v3

# 2. Export to ONNX
from src.inference import export_model_to_onnx
export_model_to_onnx(model, 'mobile_model.onnx', image_size=224)

# 3. Convert to TFLite (for Flutter app)
# Use TensorFlow's converter
```

### Workflow 2: Field Survey Analysis
```python
# 1. Collect GPS-tagged photos during field survey
# 2. Batch process all images
results = predictor.predict_batch(image_list, batch_size=32)

# 3. Generate report
import pandas as pd
df = pd.DataFrame(results)
df['gps_lat'] = gps_coordinates_lat
df['gps_lon'] = gps_coordinates_lon
df.to_csv('field_survey_report.csv')

# 4. Visualize on map (using Folium or similar)
```

### Workflow 3: Continuous Monitoring
```python
# Set up cron job or scheduler to:
# 1. Download recent drone imagery
# 2. Process with batch predictor
# 3. Compare with previous heatmaps
# 4. Send alerts if disease spread detected
# 5. Update dashboard
```

---

## ✅ Success Checklist

- [ ] Installed dependencies
- [ ] Created project structure
- [ ] Organized dataset
- [ ] Created annotations file
- [ ] Trained first model
- [ ] Ran inference on test image
- [ ] Started API server
- [ ] Tested API endpoints
- [ ] Reviewed documentation
- [ ] Ready for production!

---

**You're all set! Happy disease detecting! 🌾🔬**

For help: Check [README.md](README.md) or open an issue on GitHub.
