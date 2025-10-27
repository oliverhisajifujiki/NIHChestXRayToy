import tarfile, random, os, io
from PIL import Image

dataDir = "data"
archives = [os.path.join(dataDir, f"images_{i:02d}.tar.gz") for i in range(1, 5)]  # 01–04
targetDir = os.path.join(dataDir, "sampleXRays")
os.makedirs(targetDir, exist_ok=True)

nPerArchive = None  # target per archive // if none it takes them all

for archive in archives:
    print(f"Processing {archive}...")
    if not os.path.exists(archive):
        print(f"⚠️  Skipping {archive} (not found).")
        continue

    with tarfile.open(archive, "r:gz") as tar:
        members = [m for m in tar.getmembers() if m.name.lower().endswith((".png", ".jpg"))]
        print(f"  Found {len(members)} images inside archive.")

        sampleSize = len(members) if nPerArchive is None else min(nPerArchive, len(members))
        selectedMembers = random.sample(members, sampleSize)

        for member in selectedMembers:
            fileObj = tar.extractfile(member)
            if fileObj is not None:
                img = Image.open(io.BytesIO(fileObj.read())).convert("RGB")

                baseName = os.path.basename(member.name)
                archiveTag = os.path.basename(archive).split(".")[0]
                savePath = os.path.join(targetDir, f"{os.path.splitext(baseName)[0]}_{archiveTag}.png")

                img.save(savePath)

print("✅ Finished extracting samples.")
print(f"Total images saved: {len(os.listdir(targetDir))}")
