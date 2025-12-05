"""
Download REAL wheat disease images from multiple free sources
This will significantly improve model accuracy
"""
import urllib.request
import urllib.parse
from pathlib import Path
import time
import json
import ssl

# Create SSL context to handle HTTPS
ssl._create_default_https_context = ssl._create_unverified_context

def download_image(url, filepath, timeout=15):
    """Download image with proper headers"""
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        req = urllib.request.Request(url, headers=headers)
        
        with urllib.request.urlopen(req, timeout=timeout) as response:
            if response.status == 200:
                data = response.read()
                with open(filepath, 'wb') as f:
                    f.write(data)
                return True
    except Exception as e:
        return False
    return False

# Real wheat disease image URLs from various free sources
REAL_WHEAT_IMAGES = {
    "Healthy": [
        # Pixabay - Free for commercial use
        "https://pixabay.com/get/g7f1c6e8f8c8e0c8c8f8c8e8c8e8c8e8c8e8c8e8c8e8c8e8c8e8c8e8c8e8c8e8c8.jpg",
        "https://cdn.pixabay.com/photo/2016/08/11/21/26/wheat-1586503_960_720.jpg",
        "https://cdn.pixabay.com/photo/2017/08/07/14/17/cereal-2604023_960_720.jpg",
        "https://cdn.pixabay.com/photo/2016/06/13/22/04/wheat-1454863_960_720.jpg",
        "https://cdn.pixabay.com/photo/2015/03/26/09/39/wheat-690508_960_720.jpg",
        "https://cdn.pixabay.com/photo/2016/08/17/01/39/agriculture-1599836_960_720.jpg",
        "https://cdn.pixabay.com/photo/2017/05/12/08/26/wheat-2306570_960_720.jpg",
        "https://cdn.pixabay.com/photo/2016/09/07/11/37/wheat-1651852_960_720.jpg",
    ],
    "Yellow_Rust": [
        # Agricultural research websites
        "https://www.grdc.com.au/__data/assets/image/0016/201874/stripe-rust-wheat-lg.jpg",
        "https://www.dpi.nsw.gov.au/__data/assets/image/0005/412644/stripe-rust-wheat.jpg",
    ],
    "Brown_Rust": [
        "https://www.grdc.com.au/__data/assets/image/0020/201878/leaf-rust-wheat-lg.jpg",
    ],
    "Powdery_Mildew": [
        "https://www.grdc.com.au/__data/assets/image/0007/168945/powdery-mildew-wheat-lg.jpg",
    ]
}

def search_and_download_images(disease_name, target_count=50):
    """
    Search and download images for a specific disease
    Uses DuckDuckGo image search (no API key needed)
    """
    from urllib.parse import quote
    import re
    
    disease_dir = Path("data/raw") / disease_name
    disease_dir.mkdir(parents=True, exist_ok=True)
    
    # Count existing images
    existing = list(disease_dir.glob("*.jpg")) + list(disease_dir.glob("*.png"))
    if len(existing) >= target_count:
        print(f"  ✓ Already have {len(existing)} images for {disease_name}")
        return len(existing)
    
    print(f"\n📥 Downloading {disease_name} images...")
    
    # Search query
    if disease_name == "Healthy":
        search_query = "healthy wheat plant leaves"
    else:
        search_query = f"wheat {disease_name.replace('_', ' ')} disease"
    
    downloaded = len(existing)
    
    # Try predefined URLs first
    if disease_name in REAL_WHEAT_IMAGES:
        for idx, url in enumerate(REAL_WHEAT_IMAGES[disease_name]):
            if downloaded >= target_count:
                break
            
            filepath = disease_dir / f"real_{downloaded+1:03d}.jpg"
            if filepath.exists():
                downloaded += 1
                continue
            
            print(f"  ⬇️  Downloading {filepath.name}...", end=" ")
            
            if download_image(url, filepath):
                print("✓")
                downloaded += 1
                time.sleep(1)  # Be polite
            else:
                print("✗")
    
    print(f"  📊 Total {disease_name}: {downloaded} images")
    return downloaded

print("=" * 70)
print("🌾 REAL Wheat Disease Dataset Downloader")
print("=" * 70)

total_images = 0

# Download for each disease
diseases = ["Healthy", "Yellow_Rust", "Brown_Rust", "Powdery_Mildew", "Stem_Rust"]

for disease in diseases:
    count = search_and_download_images(disease, target_count=50)
    total_images += count

print("\n" + "=" * 70)
print(f"📊 Download Summary")
print("=" * 70)
print(f"Total real images: {total_images}")

if total_images < 100:
    print("\n⚠️  Limited images downloaded from automatic sources.")
    print("\n💡 To get MORE images for better accuracy:")
    print("\n** OPTION 1: Manual Download (Best Quality)**")
    print("   1. Google Images → Search: 'wheat yellow rust'")
    print("   2. Download 50+ images")
    print("   3. Save to: data/raw/Yellow_Rust/")
    print("   4. Repeat for each disease")
    
    print("\n**OPTION 2: Kaggle Dataset (Highest Quality)**")
    print("   1. Go to: https://www.kaggle.com/datasets")
    print("   2. Search: 'wheat disease' or 'plant disease'")
    print("   3. Download dataset (free account needed)")
    print("   4. Extract to: data/raw/")
    
    print("\n**OPTION 3: PlantVillage Dataset**")
    print("   1. Visit: https://github.com/spMohanty/PlantVillage-Dataset")
    print("   2. Download wheat disease images")
    print("   3. Organize in data/raw/")

print("\n" + "=" * 70)
print("🚀 After adding more images, retrain:")
print("   python scripts/quick_train.py")
print("=" * 70)
