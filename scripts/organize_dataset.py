"""
Copy real wheat images to organized structure
"""
import shutil
from pathlib import Path

print("=" * 70)
print("📂 Organizing REAL Wheat Disease Dataset")
print("=" * 70)

src_base = Path("temp_dataset/data/classification/Images")
dest_base = Path("data/raw")

# Clear existing data
for folder in dest_base.iterdir():
    if folder.is_dir() and folder.name != '.gitkeep':
        shutil.rmtree(folder)
        print(f"  🗑️  Cleared old: {folder.name}")

# Mapping from downloaded dataset to our classes
folder_mapping = {
    "Healthy Wheat": "Healthy",
    "Leaf Rust": "Brown_Rust",
    "Crown and Root Rot": "Crown_Root_Rot",
    "Wheat Loose Smut": "Loose_Smut"
}

total_copied = 0

for src_name, dest_name in folder_mapping.items():
    src_folder = src_base / src_name
    dest_folder = dest_base / dest_name
    
    if src_folder.exists():
        dest_folder.mkdir(parents=True, exist_ok=True)
        
        # Copy all images
        images = list(src_folder.glob("*.jpg")) + list(src_folder.glob("*.png")) + list(src_folder.glob("*.JPG"))
        
        for img in images:
            shutil.copy2(img, dest_folder / img.name)
        
        total_copied += len(images)
        print(f"  ✅ {dest_name}: {len(images)} images")

print("\n" + "=" * 70)
print(f"✅ Total: {total_copied} REAL wheat disease images!")
print("=" * 70)

# Clean up temp folder
print("\n🗑️  Removing temp_dataset...")
shutil.rmtree("temp_dataset")
print("  ✓ Cleanup complete")

print("\n🚀 Ready to train with REAL data!")
print("   Run: python scripts/quick_train.py")
