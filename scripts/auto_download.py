"""
Download wheat disease images from Wikimedia Commons and other free sources
"""
import urllib.request
from pathlib import Path
import time

def download_image(url, filepath, max_retries=3):
    """Download image with retry logic"""
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
    }
    
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=15) as response:
                if response.status == 200:
                    data = response.read()
                    with open(filepath, 'wb') as f:
                        f.write(data)
                    return True
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2)
                continue
            print(f"Failed after {max_retries} attempts: {str(e)[:50]}")
            return False
    return False

# Curated list of wheat disease images from free sources
WHEAT_IMAGES = {
    "Healthy": [
        "https://upload.wikimedia.org/wikipedia/commons/thumb/5/5a/Wheat_field.jpg/400px-Wheat_field.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/3/3a/Wheat_close-up.JPG/400px-Wheat_close-up.JPG",
        "https://cdn.pixabay.com/photo/2016/08/11/21/26/wheat-1586503_1280.jpg",
        "https://cdn.pixabay.com/photo/2017/08/07/14/17/cereal-2604023_1280.jpg",
        "https://cdn.pixabay.com/photo/2016/06/13/22/04/wheat-1454863_1280.jpg",
    ],
    "Yellow_Rust": [
        "https://upload.wikimedia.org/wikipedia/commons/thumb/6/65/Stripe_rust_on_wheat.jpg/400px-Stripe_rust_on_wheat.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/a/a5/Wheat_stripe_rust.jpg/400px-Wheat_stripe_rust.jpg",
    ],
    "Brown_Rust": [
        "https://upload.wikimedia.org/wikipedia/commons/thumb/8/89/Puccinia_triticina_on_wheat.jpg/400px-Puccinia_triticina_on_wheat.jpg",
    ],
    "Powdery_Mildew": [
        "https://upload.wikimedia.org/wikipedia/commons/thumb/4/4e/Powdery_mildew_on_wheat.jpg/400px-Powdery_mildew_on_wheat.jpg",
    ]
}

print("=" * 70)
print("🌾 Downloading Wheat Disease Images from Free Sources")
print("=" * 70)

base_dir = Path("data/raw")
total = 0
success = 0

for disease, urls in WHEAT_IMAGES.items():
    disease_dir = base_dir / disease
    disease_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n📥 {disease}:")
    
    for idx, url in enumerate(urls, 1):
        filepath = disease_dir / f"{disease.lower()}_{idx:03d}.jpg"
        
        if filepath.exists():
            print(f"  ✓ Already have: {filepath.name}")
            success += 1
            total += 1
            continue
        
        print(f"  ⬇️  Downloading {filepath.name}...", end=" ")
        total += 1
        
        if download_image(url, filepath):
            print("✓")
            success += 1
            time.sleep(1)  # Be polite
        else:
            print("✗")

print("\n" + "=" * 70)
print(f"📊 Results: {success}/{total} images downloaded successfully")
print("=" * 70)

if success < 10:
    print("\n⚠️  Limited images downloaded!")
    print("\n💡 For better results, manually download 30+ images per disease:")
    print("   1. Search Google Images: 'wheat [disease_name]'")
    print("   2. Save to: data/raw/[Disease_Name]/")
    print("   3. Then run: python scripts/quick_train.py")
else:
    print("\n✅ Ready for training!")
    print("\n🚀 Next step:")
    print("   python scripts/quick_train.py")
