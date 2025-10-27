# scripts/prepareLabels.py
# ------------------------------------------------------------
# Links sampled images to their NIH labels and creates
# a simplified binary label file (0 = normal, 1 = abnormal)
# ------------------------------------------------------------

import os
import pandas as pd
import re

# Paths
dataDir = "data"
imageDir = os.path.join(dataDir, "sampleXRays")
metaFile = os.path.join(dataDir, "Data_Entry_2017_v2020.csv")
outputFile = os.path.join("outputs", "sampleLabelsBinary.csv")

# Create outputs folder if it doesn't exist
os.makedirs("outputs", exist_ok=True)

print("Loading metadata...")
df = pd.read_csv(metaFile)

# Function to normalize filenames
def normalizeName(name):
    name = os.path.splitext(name.lower())[0]              # lowercase + strip extension
    name = re.sub(r'_images_\d+$', '', name)              # remove suffix like _images_01
    return name

# Build normalized name sets
metaNames = df["Image Index"].apply(lambda x: normalizeName(str(x)))
sampleFiles = {normalizeName(f) for f in os.listdir(imageDir)}

print(f"Found {len(sampleFiles)} sampled images.")

# Match ignoring suffixes, extensions, and case
dfSample = df[metaNames.isin(sampleFiles)].copy()
print(f"Matched {len(dfSample)} images with metadata.")

#replace "Image Index" with actual filenames from your folder
import re

# build a flexible lookup map that handles suffixes like _images_01, _images_02, etc.
lookup = {}
for f in os.listdir(imageDir):
    base = os.path.splitext(f.lower())[0]
    # store both original and stripped variants
    lookup[base] = f
    lookup[re.sub(r'_images?_\d+$', '', base)] = f  # handles _image_01, _images_02, etc.

# replace the names in the dataframe
dfSample["Image Index"] = dfSample["Image Index"].apply(
    lambda x: lookup.get(os.path.splitext(x.lower())[0], x)
)

# Simplify labels: 0 = No Finding, 1 = any abnormality
dfSample.loc[:, "Label"] = dfSample["Finding Labels"].apply(
    lambda label: 0 if label == "No Finding" else 1
)

# Save processed labels
dfSample.to_csv(outputFile, index=False)
print(f"Saved processed labels to {outputFile}")
print(dfSample["Label"].value_counts())
