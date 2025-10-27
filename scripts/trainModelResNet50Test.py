# scripts/trainModelResNet50_v2.py
# ------------------------------------------------------------
# Continues fine-tuning ResNet50 after plateau
# Adds stronger augmentations, OneCycleLR, and lower LR
# ------------------------------------------------------------

import os, random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split, Subset
from torchvision import models, transforms
from PIL import Image
import pandas as pd
from tqdm import tqdm

# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------
dataDir = os.path.join("data", "sampleXRays")
labelFile = "outputs/sampleLabelsBinary.csv"
resumePath = os.path.join("outputs", "trainedModelResNet50Test.pth")
outputDir = "outputs"

batchSize = 16
numEpochs = 5                 # fine-tune phase
learningRate = 2.5e-5            # smaller LR for smoother convergence
trainSplit = 0.8
maxTrainSamples = 5000           # keep subset constant
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs(outputDir, exist_ok=True)

# ------------------------------------------------------------
# Load labels
# ------------------------------------------------------------
df = pd.read_csv(labelFile)
df = df[df["Image Index"].apply(lambda x: os.path.exists(os.path.join(dataDir, x)))]
print(f"Found {len(df)} images with existing files.")

classCounts = df["Label"].value_counts().to_dict()
weights = torch.tensor([1/classCounts[0], 1/classCounts[1]], dtype=torch.float).to(device)
labelDict = dict(zip(df["Image Index"], df["Label"]))
print(f"Loaded {len(labelDict)} labeled samples.")

# ------------------------------------------------------------
# Dataset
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
# Stronger augmentations
# ------------------------------------------------------------
transformPipeline = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomAffine(degrees=7, translate=(0.05, 0.05), scale=(0.95, 1.05)),
    transforms.ColorJitter(brightness=0.05, contrast=0.05),
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
    transforms.RandomResizedCrop(224, scale=(0.9, 1.0)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

dataset = ChestDataset(dataDir, labelDict, transformPipeline)
indices = list(range(len(dataset)))
random.shuffle(indices)
dataset = Subset(dataset, indices[:maxTrainSamples])

trainSize = int(trainSplit * len(dataset))
valSize = len(dataset) - trainSize
trainSet, valSet = random_split(dataset, [trainSize, valSize])
trainLoader = DataLoader(trainSet, batch_size=batchSize, shuffle=True)
valLoader = DataLoader(valSet, batch_size=batchSize)

print(f"Training samples: {len(trainSet)}, Validation samples: {len(valSet)}")
print(f"Using device: {device}")

# ------------------------------------------------------------
# Load model
# ------------------------------------------------------------
model = models.resnet50(weights=None)
numFeatures = model.fc.in_features
model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(numFeatures, 2))
model.load_state_dict(torch.load(resumePath, map_location=device))
model = model.to(device)

criterion = nn.CrossEntropyLoss(weight=weights)
optimizer = optim.AdamW(model.parameters(), lr=learningRate, weight_decay=1e-4)
scheduler = optim.lr_scheduler.OneCycleLR(
    optimizer,
    max_lr=learningRate * 2.5,
    steps_per_epoch=len(trainLoader),
    epochs=numEpochs
)

# ------------------------------------------------------------
# Training loop
# ------------------------------------------------------------
print("Continuing fine-tuning...")

for epoch in range(numEpochs):
    model.train()
    runningLoss = 0.0

    for images, labels in tqdm(trainLoader, desc=f"Epoch {epoch+1}/{numEpochs}", ncols=80):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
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
modelPath = os.path.join(outputDir, "trainedModelResNet50_v2.pth")
torch.save(model.state_dict(), modelPath)
print(f"Fine-tuning complete ✅ Model saved to: {modelPath}")
