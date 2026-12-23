
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
FRAME_DIR = ROOT / "data" / "frames"

files = list(FRAME_DIR.glob("*.png"))

print("Total images:", len(files))
print("\nIMAGE DIMENSIONS")
print("-" * 40)

for file in files[:10]:
    with Image.open(file) as img:
        print(f"{file.name}: {img.size}, mode={img.mode}")

if files:
    with Image.open(files[0]) as img:
        print("\nFirst image details:")
        print("Width:", img.width)
        print("Height:", img.height)
        print("Format:", img.format)
