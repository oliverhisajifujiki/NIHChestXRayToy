# scripts/evaluateModel.py
# ------------------------------------------------------------
# End-to-end validation evaluator:
# 1. Extracts unseen images from images_05.tar.gz
# 2. Creates validation label CSV
# 3. Evaluates trained model on this validation set
# ------------------------------------------------------------

import os
import tarfile
import random
import io
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from tqdm import tqdm

# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------
dataDir = "data"
valArchive = os.path.join(dataDir, "images_05.tar.gz")
valDir = os.path.join(dataDir, "valXRays")
metaFile = os.path.join(dataDir, "Data_Entry_2017_v2020.csv")
valLabelFile = os.path.join("outputs", "valLabelsBinary.csv")
modelPath = os.path.join("outputs", "trainedModel.pth")

numExtract = 2000  # number of validation images to extract
batchSize = 32
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------------------------------------------------------------
# Step 1: Extract validation images
# ------------------------------------------------------------
os.makedirs(valDir, exist_ok=True)

existing = len(os.listdir(valDir))
if existing >= numExtract:
    print(f"✅ Validation images already exist ({existing} found). Skipping extraction.")
else:
    print(f"Extracting {numExtract} images from {valArchive} ...")
    with tarfile.open(valArchive, "r:gz") as tar:
        members = [m for m in tar.getmembers() if m.name.lower().endswith((".png", ".jpg"))]
        print(f"  Found {len(members)} total images in archive.")
        chosen = random.sample(members, min(numExtract, len(members)))

        for member in tqdm(chosen, desc="Extracting"):
            f = tar.extractfile(member)
            if f:
                img = Image.open(io.BytesIO(f.read())).convert("RGB")
                baseName = os.path.basename(member.name)
                img.save(os.path.join(valDir, baseName))

    print(f"✅ Finished extraction. Total images saved: {len(os.listdir(valDir))}")

# ------------------------------------------------------------
# Step 2: Generate validation labels
# ------------------------------------------------------------
print("Creating validation labels...")
df = pd.read_csv(metaFile)
sampleFiles = set(os.listdir(valDir))
dfVal = df[df["Image Index"].isin(sampleFiles)]
print(f"Matched {len(dfVal)} validation images with metadata.")

def simplifyLabel(label):
    return 0 if label == "No Finding" else 1

dfVal["Label"] = dfVal["Finding Labels"].apply(simplifyLabel)
os.makedirs("outputs", exist_ok=True)
dfVal.to_csv(valLabelFile, index=False)
print(f"✅ Saved validation labels to {valLabelFile}")

# ------------------------------------------------------------
# Step 3: Define dataset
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
        return img, label, imgName

# ------------------------------------------------------------
# Step 4: Load dataset and model
# ------------------------------------------------------------
dfVal = pd.read_csv(valLabelFile)
labelDict = dict(zip(dfVal["Image Index"], dfVal["Label"]))
print(f"Loaded {len(labelDict)} labeled validation samples.")

transformPipeline = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

valDataset = ChestDataset(valDir, labelDict, transformPipeline)
valLoader = DataLoader(valDataset, batch_size=batchSize, shuffle=False)

model = models.resnet18(weights=None)
numFeatures = model.fc.in_features
model.fc = nn.Linear(numFeatures, 2)
model.load_state_dict(torch.load(modelPath, map_location=device))
model = model.to(device)
model.eval()

# ------------------------------------------------------------
# Step 5: Evaluate model
# ------------------------------------------------------------
correct, total = 0, 0
allPreds, allLabels = [], []

print("\nEvaluating model on validation set...")
with torch.no_grad():
    for images, labels, _ in tqdm(valLoader, ncols=80):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, preds = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (preds == labels).sum().item()
        allPreds.extend(preds.cpu().numpy())
        allLabels.extend(labels.cpu().numpy())

acc = 100 * correct / total
print(f"\n✅ Validation accuracy on unseen images_05.tar.gz: {acc:.2f}% ({correct}/{total})")
