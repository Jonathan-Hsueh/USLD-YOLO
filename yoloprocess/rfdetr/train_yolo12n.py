from ultralytics import YOLO

ds_yamls = ["dataset/train/2025-11-10_5-Fold_Cross-val/split_1/split_1_dataset.yaml", "dataset/train/2025-11-10_5-Fold_Cross-val/split_2/split_2_dataset.yaml", "dataset/train/2025-11-10_5-Fold_Cross-val/split_3/split_3_dataset.yaml", "dataset/train/2025-11-10_5-Fold_Cross-val/split_4/split_4_dataset.yaml", "dataset/train/2025-11-10_5-Fold_Cross-val/split_5/split_5_dataset.yaml"]

results = {}

# Define your additional arguments here
#weights_paths = ["yolo12n.pt", "yolo12s.pt", "yolo12m.pt", "yolo12l.pt", "yolo12x.pt"]
weights = "yolo12n.pt"
batch = 8
project = "yolo12"
epochs = 500
lr = 0.001
rg = 0.0005

for k, dataset_yaml in enumerate(ds_yamls):
    model = YOLO(weights, task="detect")
    results[k] = model.train(
        data=dataset_yaml,
        epochs=epochs,
        batch=batch,
        project=project,
        imgsz=640,
        lr0=lr,
        weight_decay=rg,
        device=0,
        patience=25,
        plots=True,
        name=f"fold_{k + 1}"
    )  # include a
    results[k] = model.val(
        data=dataset_yaml,
        plots=True
    )
