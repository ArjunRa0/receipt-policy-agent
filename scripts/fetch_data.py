import json
from pathlib import Path
from datasets import load_dataset

OUT_DIR = Path("data/cord_test")
IMG_DIR = OUT_DIR / "images"
IMG_DIR.mkdir(parents=True, exist_ok=True)

ds = load_dataset("naver-clova-ix/cord-v2", split="test")
records = []

for idx, row in enumerate(ds):
    img_path = IMG_DIR / f"receipt_{idx:03d}.png"
    row["image"].save(img_path)
    records.append({
        "id": f"receipt_{idx:03d}",
        "image_path": str(img_path),
        "ground_truth": json.loads(row["ground_truth"]),
    })

(OUT_DIR / "metadata.json").write_text(json.dumps(records, indent=2))
print(f"Saved {len(records)} receipts to {OUT_DIR}")
