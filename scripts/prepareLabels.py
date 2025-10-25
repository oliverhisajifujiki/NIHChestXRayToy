# scripts/prepareLabels.py
# ------------------------------------------------------------
# Links sampled images to their NIH labels and creates
# a simplified binary label file (0 = normal, 1 = abnormal)
# ------------------------------------------------------------

import os
import pandas as pd

# Paths
dataDir = "data"
imageDir = os.path.join(dataDir, "sampleXRays")
metaFile = os.path.join(dataDir, "Data_Entry_2017_v2020.csv")
outputFile = os.path.join("outputs", "sampleLabelsBinary.csv")

# Create outputs folder if it doesn't exist
os.makedirs("outputs", exist_ok=True)

# Load metadata
print("Loading metadata...")
df = pd.read_csv(metaFile)

# Get sampled file names
sampleFiles = set(os.listdir(imageDir))
print(f"Found {len(sampleFiles)} sampled images.")

# Filter metadata for only sampled images
dfSample = df[df["Image Index"].isin(sampleFiles)]
print(f"Matched {len(dfSample)} images with metadata.")

# Simplify labels: 0 = No Finding, 1 = any abnormality
def simplifyLabel(label):
    return 0 if label == "No Finding" else 1

dfSample["Label"] = dfSample["Finding Labels"].apply(simplifyLabel)

# Save processed label file
dfSample.to_csv(outputFile, index=False)
print(f"Saved processed labels to {outputFile}")
print(dfSample["Label"].value_counts())
