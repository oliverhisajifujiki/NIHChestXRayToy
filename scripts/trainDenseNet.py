# scripts/trainDenseNet.py
# ------------------------------------------------------------
# Trains a binary image classifier (Normal vs Abnormal)
# using a DenseNet-121 backbone on the NIH Chest X-ray subset.
# Mirrors the ResNet50 setup for clean comparison.
# ------------------------------------------------------------

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import models, transforms
from PIL import Image
import pandas as pd
from tqdm import tqdm

# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------
dataDir = os.path.join("data", "sampleXRays")     # Folder containing sampled images
labelFile = "outputs/sampleLabelsBinary.csv"      # Labeled dataset
outputDir = "outputs"                             # Where to save model + logs

batchSize = 16
numEpochs = 8
learningRate = 2.5e-5
trainSplit = 0.8
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load and filter labels
df = pd.read_csv(labelFile)
df = df[df["Image Index"].apply(lambda x: os.path.exists(os.path.join(dataDir, x)))]
print(f"Found {len(df)} images with existing files.")

os.makedirs(outputDir, exist_ok=True)

# ------------------------------------------------------------
# Load labels
# ------------------------------------------------------------
print("Loading labels...")
labelDict = dict(zip(df["Image Index"], df["Label"]))
print(f"Loaded {len(labelDict)} labeled samples.")

# ------------------------------------------------------------
# Dataset class
# ------------------------------------------------------------
class ChestDataset(Dataset):
    def __init__(self, imageDir, labelDict, transform=None):
        self.imageDir = imageDir
        self.imageFiles = list(labelDict.keys())
        self.labels = labelDict
        self.transform = transform

    def __len__(self):
        return len(self.imageFiles)

    def __getitem__(self, idx):
        imgName = self.imageFiles[idx]
        imgPath = os.path.join(self.imageDir, imgName)
        img = Image.open(imgPath).convert("RGB")
        if self.transform:
            img = self.transform(img)
        label = torch.tensor(self.labels[imgName], dtype=torch.long)
        return img, label

# ------------------------------------------------------------
# Data preprocessing
# ------------------------------------------------------------
transformPipeline = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

dataset = ChestDataset(dataDir, labelDict, transformPipeline)
trainSize = int(trainSplit * len(dataset))
valSize = len(dataset) - trainSize
trainSet, valSet = random_split(dataset, [trainSize, valSize])
trainLoader = DataLoader(trainSet, batch_size=batchSize, shuffle=True)
valLoader = DataLoader(valSet, batch_size=batchSize)

print(f"Training samples: {len(trainSet)}, Validation samples: {len(valSet)}")
print(f"Using device: {device}")

# ------------------------------------------------------------
# Model setup (DenseNet-121)
# ------------------------------------------------------------
model = models.densenet121(weights="IMAGENET1K_V1")
numFeatures = model.classifier.in_features
model.classifier = nn.Linear(numFeatures, 2)
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learningRate, weight_decay=1e-4)

scheduler = optim.lr_scheduler.OneCycleLR(
    optimizer,
    max_lr=learningRate,
    steps_per_epoch=len(trainLoader),
    epochs=numEpochs
)

# ------------------------------------------------------------
# Training loop (with mixed precision)
# ------------------------------------------------------------
print("Starting training...")
scaler = torch.cuda.amp.GradScaler()

for epoch in range(numEpochs):
    model.train()
    runningLoss = 0.0

    for images, labels in tqdm(trainLoader, desc=f"Epoch {epoch+1}/{numEpochs}", ncols=80):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()

        with torch.cuda.amp.autocast():
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        runningLoss += loss.item()

    avgLoss = runningLoss / len(trainLoader)
    print(f"Epoch {epoch+1}: Training Loss = {avgLoss:.4f}")

    # Validation
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in valLoader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (preds == labels).sum().item()

    valAcc = 100 * correct / total
    print(f"Validation Accuracy after epoch {epoch+1}: {valAcc:.2f}%\n")

# ------------------------------------------------------------
# Save model
# ------------------------------------------------------------
modelPath = os.path.join(outputDir, "trainedDenseNet.pth")
torch.save(model.state_dict(), modelPath)
print(f"Training complete ✅ Model saved to: {modelPath}")
