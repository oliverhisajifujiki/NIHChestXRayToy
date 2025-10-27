import pandas as pd, os

df = pd.read_csv("outputs/sampleLabelsBinary.csv")
imageDir = "data/sampleXRays"

sample_files = set(os.listdir(imageDir))
csv_names = set(df["Image Index"])

missing = [f for f in csv_names if f not in sample_files]
print(f"{len(missing)} label entries don’t have a matching file.")
print("Example mismatches:", missing[:10])


import os, pandas as pd, re

imageDir = "data/sampleXRays"
labelFile = "outputs/sampleLabelsBinary.csv"

# Load everything
df = pd.read_csv(labelFile)
imageFiles = sorted(os.listdir(imageDir))

# Normalize patterns for comparison
def normalize(s):
    s = s.lower()
    s = os.path.splitext(s)[0]
    s = re.sub(r'_images_\d+$', '', s)
    s = re.sub(r'_image_\d+$', '', s)
    return s

csvNames = {normalize(x) for x in df["Image Index"]}
imgNames = {normalize(x) for x in imageFiles}

missing = [x for x in csvNames if x not in imgNames]
extra = [x for x in imgNames if x not in csvNames]

print(f"{len(missing)} CSV entries not found in folder")
print(f"{len(extra)} files not referenced in CSV")
print("\nExamples of missing:")
print(missing[:10])
print("\nExamples of extra:")
print(extra[:10])
