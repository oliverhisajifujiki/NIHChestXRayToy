import os
import torch
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import random
import pandas as pd

# --------------------------------------------------------------------
# CONFIGURATION
# --------------------------------------------------------------------

# go up one level from 'scripts/' to the project root
rootDir = os.path.dirname(os.path.dirname(__file__))

labelFile = os.path.join(rootDir, "outputs", "sampleLabelsBinary.csv")
modelPath = os.path.join(rootDir, "outputs", "trainedModelOld.pth")
dataDir  = os.path.join(rootDir, "data", "sampleXrays")
saveDir  = os.path.join(rootDir, "outputs", "gradcamBatch")

os.makedirs(saveDir, exist_ok=True)


# force CPU to avoid interfering with GPU training
device = torch.device("cpu")

# --------------------------------------------------------------------
# LOAD LABELS + MODEL
# --------------------------------------------------------------------
df = pd.read_csv(labelFile)
labelDict = dict(zip(df["Image Index"], df["Label"]))
imageFiles = list(labelDict.keys())

transformPipeline = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

model = models.resnet18(weights=None)
numFeatures = model.fc.in_features
model.fc = torch.nn.Linear(numFeatures, 2)
model.load_state_dict(torch.load(modelPath, map_location=device))
model = model.to(device)
model.eval()

# hook setup once
gradients = None
activations = None
def saveGradients(module, gradInput, gradOutput):
    global gradients
    gradients = gradOutput[0]
def saveActivations(module, input, output):
    global activations
    activations = output
targetLayer = model.layer4[1].conv2
targetLayer.register_forward_hook(saveActivations)
targetLayer.register_full_backward_hook(saveGradients)

# --------------------------------------------------------------------
# Grad-CAM function: saves both original and Grad-CAM images
# --------------------------------------------------------------------
def gradcamForImage(imageName, idx):
    global gradients, activations

    imagePath = os.path.join(dataDir, imageName)
    trueLabel = labelDict[imageName]

    img = Image.open(imagePath).convert("RGB")
    inputTensor = transformPipeline(img).unsqueeze(0).to(device)

    # forward/backward
    output = model(inputTensor)
    predClass = output.argmax(dim=1).item()
    model.zero_grad()
    score = output[0, predClass]
    score.backward()

    # Grad-CAM heatmap
    gradients = gradients.mean(dim=[2, 3], keepdim=True)
    cam = (activations * gradients).sum(dim=1, keepdim=True)
    cam = F.relu(cam)
    cam = F.interpolate(cam, size=(224, 224), mode='bilinear', align_corners=False)
    cam = cam.squeeze().cpu().detach().numpy()
    cam -= cam.min()
    cam /= cam.max()

    # overlay
    imgOriginal = np.array(img.resize((224, 224))) / 255.0
    heatmap = plt.cm.jet(cam)[:, :, :3]
    overlay = 0.4 * heatmap + 0.6 * imgOriginal
    overlay = np.clip(overlay, 0, 1)

    # ----------------------------------------------------------------
    # Save both: original and Grad-CAM overlay
    # ----------------------------------------------------------------
    baseName = f"xray_{idx:03d}"

    # original
    origPath = os.path.join(saveDir, f"{baseName}_orig.png")
    Image.fromarray((imgOriginal * 255).astype(np.uint8)).save(origPath)

    # grad-cam overlay
    gradcamPath = os.path.join(saveDir, f"{baseName}_gradcam.png")
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(overlay)
    ax.set_title(f"Pred: {'Abn' if predClass==1 else 'Norm'} | True: {'Abn' if trueLabel==1 else 'Norm'}")
    ax.axis("off")
    sm = plt.cm.ScalarMappable(cmap="jet")
    sm.set_array([])
    plt.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(gradcamPath)
    plt.close(fig)

    return baseName, origPath, gradcamPath, predClass, trueLabel


# --------------------------------------------------------------------
# MAIN LOOP: 100 unique images
# --------------------------------------------------------------------
chosen = random.sample(imageFiles, 100)
records = []

for i, imgName in enumerate(chosen, 1):
    base, origPath, gradcamPath, pred, true = gradcamForImage(imgName, i)
    records.append((base, origPath, gradcamPath, imgName, pred, true))
    print(f"{i:03d}: saved {origPath} and {gradcamPath}")

# save CSV summary
dfOut = pd.DataFrame(records,
    columns=["base", "orig_file", "gradcam_file", "image_name", "predicted", "true"]
)
dfOut.to_csv(os.path.join(saveDir, "labels.csv"), index=False)
print("✅ Finished generating 100 paired Grad-CAM visualizations.")
