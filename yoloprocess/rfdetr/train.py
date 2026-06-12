results = {}

split_paths = ["kfolds/split_1/", "kfolds/split_2/", "kfolds/split_3/", "kfolds/split_4/", "kfolds/split_5/"]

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