"""
Quick Train - Train a real wheat disease detection model
Simplified version that works with minimal setup
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from pathlib import Path
import time

print("=" * 70)
print("🌾 WheatDetect AI - Quick Model Training")
print("=" * 70)

# Check for GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\n📱 Using device: {device}")

# Data paths
data_dir = Path("data/raw")

if not data_dir.exists() or not any(data_dir.iterdir()):
    print("\n❌ ERROR: No dataset found!")
    print("\n📥 Please download dataset first:")
    print("   python scripts/download_dataset.py")
    print("\nOr manually add images to: data/raw/Disease_Name/")
    exit(1)

# Count images
total_images = sum(1 for _ in data_dir.rglob("*.jpg")) + sum(1 for _ in data_dir.rglob("*.png"))
print(f"\n📊 Found {total_images} images")

if total_images < 50:
    print("\n⚠️  WARNING: Very few images found!")
    print("   Recommended: At least 100 images per disease class")
    print("   Current setup may not give accurate results")
    
    response = input("\n❓ Continue anyway? (yes/no): ")
    if response.lower() != 'yes':
        exit(0)

# Data transforms
print("\n🔧 Setting up data pipeline...")
train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(30),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

val_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Load dataset
print("📁 Loading dataset...")
try:
    full_dataset = datasets.ImageFolder(data_dir, transform=train_transforms)
    
    # Split into train/val
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(full_dataset, [train_size, val_size])
    
    # Update val dataset transforms
    val_dataset.dataset.transform = val_transforms
    
    print(f"  ✓ Training samples: {train_size}")
    print(f"  ✓ Validation samples: {val_size}")
    print(f"  ✓ Classes: {full_dataset.classes}")
    
    num_classes = len(full_dataset.classes)
    class_names = full_dataset.classes
    
except Exception as e:
    print(f"\n❌ Error loading dataset: {e}")
    print("\n💡 Make sure images are organized as:")
    print("   data/raw/Disease_Name/image.jpg")
    exit(1)

# Create dataloaders
batch_size = 16
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

# Create model
print(f"\n🤖 Creating MobileNetV3 model...")
model = models.mobilenet_v3_small(pretrained=True)
model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
model = model.to(device)

print(f"  ✓ Parameters: {sum(p.numel() for p in model.parameters()):,}")

# Training setup
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
num_epochs = 10  # Quick training

print(f"\n🏋️ Starting training for {num_epochs} epochs...")
print("=" * 70)

best_acc = 0.0

for epoch in range(num_epochs):
    # Training
    model.train()
    train_loss = 0.0
    train_correct = 0
    train_total = 0
    
    print(f"\nEpoch {epoch+1}/{num_epochs}")
    print("-" * 70)
    
    for batch_idx, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item()
        _, predicted = outputs.max(1)
        train_total += labels.size(0)
        train_correct += predicted.eq(labels).sum().item()
        
        if (batch_idx + 1) % 10 == 0:
            print(f"  Batch {batch_idx+1}/{len(train_loader)} - Loss: {loss.item():.4f}")
    
    train_acc = 100. * train_correct / train_total
    avg_train_loss = train_loss / len(train_loader)
    
    # Validation
    model.eval()
    val_correct = 0
    val_total = 0
    
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            val_total += labels.size(0)
            val_correct += predicted.eq(labels).sum().item()
    
    val_acc = 100. * val_correct / val_total
    
    print(f"\n📊 Epoch {epoch+1} Results:")
    print(f"   Train Loss: {avg_train_loss:.4f} | Train Acc: {train_acc:.2f}%")
    print(f"   Val Acc: {val_acc:.2f}%")
    
    # Save best model
    if val_acc > best_acc:
        best_acc = val_acc
        print(f"   ✓ New best accuracy! Saving model...")
        
        # Save model
        save_dir = Path("models/production")
        save_dir.mkdir(parents=True, exist_ok=True)
        
        torch.save({
            'model_state_dict': model.state_dict(),
            'class_names': class_names,
            'num_classes': num_classes,
            'accuracy': val_acc
        }, save_dir / 'wheat_disease_model.pth')

print("\n" + "=" * 70)
print("✅ Training Complete!")
print("=" * 70)
print(f"\n🎯 Best Validation Accuracy: {best_acc:.2f}%")
print(f"\n💾 Model saved to: models/production/wheat_disease_model.pth")
print(f"\n📋 Classes: {class_names}")
print("\n🚀 Next step: Update demo to use this trained model!")
print("=" * 70)
