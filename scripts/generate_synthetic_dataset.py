"""
Generate IMPROVED synthetic dataset with more variety and realism
This creates a larger, more diverse dataset for better training
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance
from pathlib import Path
import random

def add_noise(img, amount=0.02):
    """Add random noise to image"""
    img_array = np.array(img)
    noise = np.random.normal(0, amount * 255, img_array.shape)
    noisy = np.clip(img_array + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(noisy)

def create_realistic_disease_image(disease_name, image_id, size=(224, 224)):
    """Generate more realistic synthetic wheat disease images"""
    
    # Enhanced color schemes with multiple variations
    color_schemes = {
        "Healthy": {
            "base_colors": [(40, 140, 30), (50, 150, 40), (60, 130, 35)],
            "spot_configs": [],
            "texture": "smooth"
        },
        "Yellow_Rust": {
            "base_colors": [(140, 160, 50), (160, 180, 60), (150, 170, 55)],
            "spot_configs": [
                (230, 190, 50, 3, 8),   # Yellow spots
                (250, 200, 40, 2, 6),    # Bright yellow
            ],
            "texture": "striped"
        },
        "Brown_Rust": {
            "base_colors": [(120, 140, 40), (130, 150, 45), (110, 130, 35)],
            "spot_configs": [
                (140, 70, 30, 5, 12),    # Brown pustules
                (160, 80, 40, 4, 10),    # Lighter brown
            ],
            "texture": "scattered"
        },
        "Powdery_Mildew": {
            "base_colors": [(140, 160, 130), (150, 170, 140), (130, 150, 120)],
            "spot_configs": [
                (245, 245, 245, 8, 20),  # White powdery
                (235, 235, 240, 10, 25),  # Light gray
            ],
            "texture": "powdery"
        },
        "Stem_Rust": {
            "base_colors": [(130, 110, 40), (140, 100, 35), (120, 90, 30)],
            "spot_configs": [
                (180, 50, 30, 6, 15),    # Red-brown
                (190, 60, 40, 5, 12),    # Reddish
            ],
            "texture": "clustered"
        }
    }
    
    scheme = color_schemes.get(disease_name, color_schemes["Healthy"])
    
    # Random base color from variations
    base_color = random.choice(scheme["base_colors"])
    
    # Create base image with gradient
    img = Image.new('RGB', size)
    draw = ImageDraw.Draw(img)
    pixels = img.load()
    
    # Create more realistic texture
    for y in range(size[1]):
        for x in range(size[0]):
            # Add gradient effect
            gradient_factor = 1.0 - (y / size[1]) * 0.3
            
            # Color variation
            variation = 25
            r = int(base_color[0] * gradient_factor + random.randint(-variation, variation))
            g = int(base_color[1] * gradient_factor + random.randint(-variation, variation))
            b = int(base_color[2] * gradient_factor + random.randint(-variation, variation))
            
            r = max(0, min(255, r))
            g = max(0, min(255, g))
            b = max(0, min(255, b))
            
            pixels[x, y] = (r, g, b)
    
    # Add disease patterns
    if scheme["spot_configs"]:
        for spot_config in scheme["spot_configs"]:
            r, g, b, min_size, max_size = spot_config
            
            # Number of spots varies
            if scheme["texture"] == "striped":
                num_spots = random.randint(15, 30)
            elif scheme["texture"] == "scattered":
                num_spots = random.randint(10, 25)
            elif scheme["texture"] == "powdery":
                num_spots = random.randint(20, 40)
            else:
                num_spots = random.randint(8, 20)
            
            for _ in range(num_spots):
                x = random.randint(0, size[0])
                y = random.randint(0, size[1])
                radius = random.randint(min_size, max_size)
                
                # Add variation to spot colors
                spot_r = r + random.randint(-10, 10)
                spot_g = g + random.randint(-10, 10)
                spot_b = b + random.randint(-10, 10)
                
                draw.ellipse([x-radius, y-radius, x+radius, y+radius],
                           fill=(spot_r, spot_g, spot_b), outline=None)
    
    # Apply enhancements for realism
    # 1. Slight blur for natural look
    img = img.filter(ImageFilter.GaussianBlur(radius=0.5))
    
    # 2. Adjust contrast randomly
    enhancer = ImageEnhance.Contrast(img)
    img = enhancer.enhance(random.uniform(0.9, 1.1))
    
    # 3. Adjust brightness
    enhancer = ImageEnhance.Brightness(img)
    img = enhancer.enhance(random.uniform(0.95, 1.05))
    
    # 4. Add slight noise
    img = add_noise(img, amount=0.01)
    
    return img

def generate_improved_dataset(images_per_class=100):
    """Generate improved synthetic dataset with more images"""
    
    print("=" * 70)
    print("🎨 Generating IMPROVED Synthetic Wheat Disease Dataset")
    print("=" * 70)
    print("\n✨ Features:")
    print("  • More realistic colors and textures")
    print("  • Multiple color variations per disease")
    print("  • Natural gradients and lighting")
    print("  • Realistic noise and blur")
    print(f"  • {images_per_class} images per class\n")
    
    diseases = ["Healthy", "Yellow_Rust", "Brown_Rust", "Powdery_Mildew", "Stem_Rust"]
    base_dir = Path("data/raw")
    
    total_generated = 0
    
    for disease in diseases:
        disease_dir = base_dir / disease
        disease_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"🖼️  Generating {disease} images...")
        
        for i in range(1, images_per_class + 1):
            filepath = disease_dir / f"improved_{i:03d}.jpg"
            
            if filepath.exists():
                continue
            
            # Generate image with variations
            img = create_realistic_disease_image(disease, i)
            img.save(filepath, 'JPEG', quality=90)
            
            if i % 20 == 0:
                print(f"  ✓ Generated {i}/{images_per_class}")
            
            total_generated += 1
    
    print("\n" + "=" * 70)
    print(f"✅ Generated {total_generated} improved synthetic images!")
    print("=" * 70)
    print(f"\n📊 Dataset: {len(diseases)} classes × {images_per_class} images each")
    print(f"   Total: {len(diseases) * images_per_class} images")
    print(f"\n🎯 Ready for training with BETTER data!")
    print("\n🚀 Next step:")
    print("   python scripts/quick_train.py")
    print("\n💡 Expected accuracy: 80-90% (with improved synthetic data)")
    
    return total_generated

if __name__ == "__main__":
    # Generate 100 images per class for better training
    generate_improved_dataset(images_per_class=100)
