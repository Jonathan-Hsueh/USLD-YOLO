from pathlib import Path
import json
import shutil
import pandas as pd
from sklearn.model_selection import KFold
import random

dataset_path = Path("dataset/train")
json_file = dataset_path / "_annotations.coco.json"
output_dir = Path("kfolds")

print(f"Loading annotations from {json_file}...")
with open(json_file, 'r') as f:
    coco_data = json.load(f)

images_info = {img['id']: img for img in coco_data['images']}
annotations = coco_data['annotations']

# Create Index for K-Fold
image_ids = sorted(list(images_info.keys()))

# Optional: Stratified split based on class counts
categories = {cat['id']: cat['name'] for cat in coco_data['categories']}
cls_idx = sorted(categories.keys())
labels_df = pd.DataFrame(0.0, columns=cls_idx, index=image_ids)

for ann in annotations:
    img_id = ann['image_id']
    cat_id = ann['category_id']
    if img_id in labels_df.index:
        labels_df.loc[img_id, cat_id] += 1

# ================= K-FOLD SPLIT & SAVE =================
random.seed(42)
ksplit = 5
kf = KFold(n_splits=ksplit, shuffle=True, random_state=42)

# Clean/Create output directory
if output_dir.exists():
    shutil.rmtree(output_dir)
output_dir.mkdir(parents=True, exist_ok=True)

split_paths = [] # Store paths to feed into training loop

print(f"Starting {ksplit}-Fold Split for RF-DETR...")

for i, (train_idx, val_idx) in enumerate(kf.split(labels_df), start=1):
    split_name = f"split_{i}"
    split_dir = output_dir / split_name
    split_dir.mkdir(parents=True, exist_ok=True)
    
    # Store this path for the training loop
    split_paths.append(split_dir.resolve().as_posix())

    # Create RF-DETR specific subfolders
    # RF-DETR expects: dataset_dir/train/_annotations.coco.json
    (split_dir / "train").mkdir(parents=True, exist_ok=True)
    (split_dir / "valid").mkdir(parents=True, exist_ok=True) # "valid" not "val" for Roboflow standard

    # Get Image IDs for this fold
    train_img_ids = set(labels_df.iloc[train_idx].index)
    val_img_ids = set(labels_df.iloc[val_idx].index)
    
    # Initialize JSON structures
    split_jsons = {
        "train": {"images": [], "annotations": [], "categories": coco_data['categories']},
        "valid": {"images": [], "annotations": [], "categories": coco_data['categories']}
    }

    # --- Distribute Images ---
    print(f"[{split_name}] Copying images...")
    for img_id, img_data in images_info.items():
        if img_id in train_img_ids:
            subset = "train"
        elif img_id in val_img_ids:
            subset = "valid"
        else:
            continue

        # Add image info to JSON
        split_jsons[subset]["images"].append(img_data)
        
        # Copy image file directly into train/ or valid/ folder
        src_path = dataset_path / img_data['file_name']
        dst_path = split_dir / subset / img_data['file_name']
        
        if src_path.exists():
            shutil.copy(src_path, dst_path)
        else:
            print(f"Warning: Image missing {src_path}")

    # --- Distribute Annotations ---
    for ann in annotations:
        if ann['image_id'] in train_img_ids:
            split_jsons["train"]["annotations"].append(ann)
        elif ann['image_id'] in val_img_ids:
            split_jsons["valid"]["annotations"].append(ann)

    # --- Save JSON Files (Must be named _annotations.coco.json) ---
    with open(split_dir / "train" / "_annotations.coco.json", 'w') as f:
        json.dump(split_jsons["train"], f)
        
    with open(split_dir / "valid" / "_annotations.coco.json", 'w') as f:
        json.dump(split_jsons["valid"], f)

print("Splitting complete.")

# ================= TRAINING LOOP =================
results = {}

import sys
sys.exit()
from rfdetr import RFDETRBase

epochs = 500
batch = 8
project = "rfdetr"

for k, dataset_dir in enumerate(split_paths):
    model = RFDETRBase()
    results[k] = model.train( 
        dataset_dir=dataset_dir, 
        epochs=epochs, 
        batch=batch, 
        project=project, 
        imgsz=640,
        device=0,
        patience=10,
        plots=True,
        name=f"fold_{k + 1}"
    )  # include a
    results[k] = model.val(
        data=dataset_dir, 
        plots=True
    )