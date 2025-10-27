# scripts/trainModel.py
# ------------------------------------------------------------
# Trains a binary image classifier (Normal vs Abnormal)
# using a ResNet18 backbone on the NIH Chest X-ray subset.
# Expects:
#   - Images in: data/sampleXrays/
#   - Labels in: outputs/sampleLabelsBinary.csv
# Saves:
#   - Model weights: outputs/trainedModel.pth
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
labelFile = "outputs/sampleLabelsBinary.csv"       # Labeled dataset
outputDir = "outputs"                              # Where to save model + logs

batchSize = 16                                    # Adjust depending on RAM
numEpochs = 15                                   # Increase for longer training
learningRate = 1e-4                               # Good for fine-tuning
trainSplit = 0.8                                  # 80% training, 20% validation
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
df = pd.read_csv(labelFile)
labelDict = dict(zip(df["Image Index"], df["Label"]))
print(f"Loaded {len(labelDict)} labeled samples.")

# ------------------------------------------------------------
# Dataset class
# ------------------------------------------------------------
class ChestDataset(Dataset):
    """
    Custom dataset for NIH chest X-rays.
    Loads image and corresponding label (0 or 1).
    """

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
    transforms.Resize((224, 224)),  # Match ResNet input size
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
# Model setup
# ------------------------------------------------------------
model = models.resnet18(weights="IMAGENET1K_V1")
numFeatures = model.fc.in_features
model.fc = nn.Linear(numFeatures, 2)  # Two output classes: normal vs abnormal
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
# Training loop
# ------------------------------------------------------------
# ------------------------------------------------------------
# Training loop (with mixed precision)
# ------------------------------------------------------------
print("Starting training...")

scaler = torch.cuda.amp.GradScaler()  # ✅ new line

for epoch in range(numEpochs):
    model.train()
    runningLoss = 0.0

    for images, labels in tqdm(trainLoader, desc=f"Epoch {epoch+1}/{numEpochs}", ncols=80):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()

        # ✅ main mixed precision block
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

# ------------------------------------------------------------
# Save model
# ------------------------------------------------------------
modelPath = os.path.join(outputDir, "trainedModel.pth")
torch.save(model.state_dict(), modelPath)
print(f"Training complete ✅ Model saved to: {modelPath}")
