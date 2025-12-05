"""
Quick fix: Use a pre-trained model from ImageNet that transfers better
This will work better with real-world images
"""
import torch
import torch.nn as nn
from torchvision import models, transforms
from pathlib import Path
import sys

# Add project to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

print("=" * 70)
print("🔧 FIXING MODEL - Better Transfer Learning Approach")
print("=" * 70)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\n📱 Using device: {device}")

# Load dataset
data_dir = Path("data/raw")
train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

dataset = ImageFolder(data_dir, transform=train_transforms)
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

print(f"\n📊 Dataset: {len(dataset)} images")
print(f"   Classes: {dataset.classes}")

# Create model with BETTER transfer learning
print(f"\n🤖 Creating EfficientNet-B0 model (better for real images)...")
model = models.efficientnet_b0(pretrained=True)  # Use pretrained weights

# Freeze early layers (keep ImageNet knowledge)
for param in list(model.parameters())[:-10]:
    param.requires_grad = False

# Only retrain final layers
num_classes = len(dataset.classes)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
model = model.to(device)

print(f"   ✓ Using ImageNet pre-trained weights")
print(f"   ✓ Only training final layers (better generalization)")

# Training with label smoothing to prevent overconfidence
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=0.0001)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=16)

print(f"\n🏋️ Training for 15 epochs with label smoothing...")
print("=" * 70)

best_acc = 0.0

for epoch in range(15):
    model.train()
    train_loss = 0.0
    train_correct = 0
    train_total = 0
    
    for images, labels in train_loader:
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
    
    train_acc = 100. * train_correct / train_total
    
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
    
    print(f"Epoch {epoch+1}/15 - Train: {train_acc:.1f}%, Val: {val_acc:.1f}%")
    
    if val_acc > best_acc:
        best_acc = val_acc
        save_dir = Path("models/production")
        save_dir.mkdir(parents=True, exist_ok=True)
        
        torch.save({
            'model_state_dict': model.state_dict(),
            'class_names': dataset.classes,
            'num_classes': num_classes,
            'accuracy': val_acc,
            'model_type': 'efficientnet_b0'
        }, save_dir / 'wheat_disease_model.pth')
        print(f"   ✓ Saved! (Best: {best_acc:.1f}%)")

print("\n" + "=" * 70)
print(f"✅ Training Complete!")
print(f"   Best Accuracy: {best_acc:.1f}%")
print(f"   Model: EfficientNet-B0 (better for real images)")
print("=" * 70)
