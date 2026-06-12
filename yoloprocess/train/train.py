from ultralytics import YOLO

ds_yamls = ['dataset/2025-12-12_5-Fold_Cross-val/split_1/split_1_dataset.yaml', 'dataset/2025-12-12_5-Fold_Cross-val/split_2/split_2_dataset.yaml', 'dataset/2025-12-12_5-Fold_Cross-val/split_3/split_3_dataset.yaml', 'dataset/2025-12-12_5-Fold_Cross-val/split_4/split_4_dataset.yaml', 'dataset/2025-12-12_5-Fold_Cross-val/split_5/split_5_dataset.yaml']

results = {}

# Define your additional arguments here
lr = 0.001
rg = 0.0005
weights_paths = ["yolo12n.pt", "yolov11n.pt", "yolov10n.pt", "yolov9n.pt", "yolov8n.pt"] 
batch = 8
project = "kfold_lesion"
epochs = 500

for weights in weights_paths:
    for k, dataset_yaml in enumerate(ds_yamls):
        model = YOLO(weights, task="detect")
        results[k] = model.train( 
            data=dataset_yaml, 
            epochs=epochs, 
            batch=batch, 
            project=project + f"_{lr}_{rg}_{weights}", 
            imgsz=640,
            lr0=lr,
            weight_decay=rg,
            device=0,
            patience=10,
            plots=True,
            name=f"fold_{k + 1}"
        )  # include a
        results[k] = model.val(
            data=dataset_yaml, 
            plots=True
        )




