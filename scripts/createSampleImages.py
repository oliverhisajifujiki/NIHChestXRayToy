import tarfile, random, os, io
from PIL import Image

archives = ["images_01.tar.gz", "images_02.tar.gz", "images_03.tar.gz", "images_04.tar.gz"]
target_dir = "sample_xrays"
os.makedirs(target_dir, exist_ok=True)

n_per_archive = 600  # ~2400 images total

for archive in archives:
    with tarfile.open(archive, "r:gz") as tar:
        members = [m for m in tar.getmembers() if m.name.endswith(".png") or m.name.endswith(".jpg")]
        for m in random.sample(members, n_per_archive):
            f = tar.extractfile(m)
            if f is not None:
                img = Image.open(io.BytesIO(f.read())).convert("RGB")
                img.save(os.path.join(target_dir, os.path.basename(m.name)))
