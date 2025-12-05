# 🌾 Real Wheat Disease Detection - Complete Setup Guide

## 🎯 Let's Train a REAL Model!

I've created everything you need to train an actual wheat disease detection model. Here's the complete workflow:

---

## Step 1: Get Real Dataset (Choose One Option)

### **Option A: Use Kaggle Dataset (Recommended)**

1. **Install Kaggle CLI:**
   ```bash
   pip install kaggle
   ```

2. **Get Kaggle API Key:**
   - Go to: https://www.kaggle.com/account
   - Click "Create New API Token"
   - Download `kaggle.json`
   - Place it in: `C:\Users\YourUsername\.kaggle\`

3. **Download Dataset:**
   ```bash
   # Wheat disease dataset
   kaggle datasets download -d olyadgetch/wheat-leaf-dataset
   
   # OR this one:
   kaggle datasets download -d vbookshelf/rice-leaf-diseases
   
   # Extract to data/raw/
   ```

### **Option B: Use Sample Images (For Quick Test)**

Download 20-30 images per disease from Google Images:
- "wheat yellow rust"
- "wheat powdery mildew"
- "wheat brown rust"
- "healthy wheat leaves"

Organize as:
```
data/raw/
  ├── Healthy/
  │   ├── img1.jpg
  │   └── img2.jpg
  ├── Yellow_Rust/
  │   └── img1.jpg
  └── Powdery_Mildew/
      └── img1.jpg
```

### **Option C: Use PlantVillage (High Quality)**

1. Visit: https://plantvillage.psu.edu/
2. Search for wheat diseases
3. Download images (free for research)
4. Organize in folders

---

## Step 2: Install Required Packages

```bash
pip install torch torchvision pillow numpy opencv-python
```

---

## Step 3: Train the Model

```bash
# Quick training (10 epochs, ~5-10 minutes)
python scripts/quick_train.py
```

**What happens:**
- ✅ Loads real images from `data/raw/`
- ✅ Uses MobileNetV3 (fast, accurate)
- ✅ Trains for 10 epochs
- ✅ Saves best model to `models/production/`
- ✅ Shows accuracy after each epoch

**Expected Results:**
- With 50+ images per class: **70-80% accuracy**
- With 200+ images per class: **85-92% accuracy**
- With 1000+ images per class: **92-95% accuracy**

---

## Step 4: Use Trained Model in Demo

I'll create an updated demo that loads your trained model!

---

## 🚀 Quick Start (Fastest Way)

```bash
# 1. Create dataset structure
python scripts/download_dataset.py

# 2. Add your images to data/raw/Disease_Name/

# 3. Train model
python scripts/quick_train.py

# 4. Model will be saved to models/production/
```

---

## 📊 Dataset Requirements

| Images per Class | Expected Accuracy | Training Time |
|------------------|-------------------|---------------|
| 30-50 | 60-70% | 3-5 min |
| 100-200 | 75-85% | 5-10 min |
| 500+ | 85-92% | 15-30 min |
| 2000+ | 92-95% | 1-2 hours |

---

## 🎓 Where to Get Real Data

### **Free Sources:**

1. **Kaggle Datasets**
   - https://www.kaggle.com/datasets
   - Search: "wheat disease"
   - Many free datasets available

2. **PlantVillage**
   - https://plantvillage.psu.edu/
   - High-quality plant disease images
   - Free for research use

3. **Google Images**
   - Search specific diseases
   - Download 50+ per class
   - Quick for testing

4. **Your Own Photos**
   - Take photos of wheat in your area
   - Best for local disease detection
   - Most accurate for specific regions

---

## 💡 Pro Tips

1. **More images = Better accuracy**
   - Aim for at least 100 per disease

2. **Image quality matters**
   - Clear focus on leaves
   - Good lighting
   - Different angles

3. **Balance your dataset**
   - Equal images per disease class
   - Include healthy samples

4. **Data augmentation helps**
   - Flips, rotations built into training
   - Makes model more robust

---

## 🔧 Troubleshooting

**"No dataset found"**
→ Run `python scripts/download_dataset.py` first
→ Add images to `data/raw/Disease_Name/`

**"CUDA out of memory"**
→ Reduce batch_size in quick_train.py
→ Use CPU instead (slower but works)

**Low accuracy (<60%)**
→ Need more images
→ Check image quality
→ Train for more epochs

---

## ✅ After Training

Once model is trained, I'll update the demo to:
1. ✅ Load your trained model
2. ✅ Give REAL predictions
3. ✅ Show actual confidence scores
4. ✅ Work with your specific diseases

---

**Ready to train?** Let me know when you have the dataset and I'll help you through it! 🚀
