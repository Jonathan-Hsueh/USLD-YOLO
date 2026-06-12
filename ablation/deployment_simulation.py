import os
import time
import csv
import torch
import torch.nn.functional as F
import supervision as sv
from ablation_tester import generate_model
from tensor_transform import get_original_img

CLASSIFIER = "BaseModel"
MALIG_VER = 12
BEN_VER = 12
WARMUP_N = 15
TOTAL_N = 100
OUTPUT_CSV = "deployment_simulation_results.csv"

DATA_DIRS = {
    "benign": "benign/",
    "malignant": "malignant/",
    "normal": "normal/",
}

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def collect_images(data_dirs):
    images = []
    for class_folder, folder_path in data_dirs.items():
        if not os.path.isdir(folder_path):
            continue
        for fname in sorted(os.listdir(folder_path)):
            if os.path.splitext(fname)[1].lower() in IMG_EXTS:
                images.append((fname, class_folder, os.path.join(folder_path, fname)))
    return images


def run_one(img_path, class_model, malig_model, ben_model):
    torch.cuda.reset_peak_memory_stats()
    t_wall_start = time.perf_counter()

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    _, IMG = get_original_img(img_path=img_path, device=device)
    torch.cuda.synchronize()
    t_preprocess_ms = (time.perf_counter() - t0) * 1000

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        logits = class_model(IMG)
    torch.cuda.synchronize()
    t_classifier_ms = (time.perf_counter() - t0) * 1000

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    probs = F.softmax(logits, dim=1)
    prediction = torch.argmax(probs, dim=1)[0].item()
    torch.cuda.synchronize()
    t_route_ms = (time.perf_counter() - t0) * 1000

    if prediction == 0:
        route_taken = "benign"
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        result = ben_model(source=img_path, verbose=False)[0]
        torch.cuda.synchronize()
        t_yolo_ms = (time.perf_counter() - t0) * 1000
    elif prediction == 1:
        route_taken = "malignant"
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        result = malig_model(source=img_path, verbose=False)[0]
        torch.cuda.synchronize()
        t_yolo_ms = (time.perf_counter() - t0) * 1000
    else:
        route_taken = "null"
        result = None
        t_yolo_ms = 0.0

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    if result is not None:
        sv.Detections.from_ultralytics(result)
    torch.cuda.synchronize()
    t_postprocess_ms = (time.perf_counter() - t0) * 1000

    t_end_to_end_ms = (time.perf_counter() - t_wall_start) * 1000

    return {
        "route_taken": route_taken,
        "t_preprocess_ms": t_preprocess_ms,
        "t_classifier_ms": t_classifier_ms,
        "t_route_ms": t_route_ms,
        "t_yolo_ms": t_yolo_ms,
        "t_postprocess_ms": t_postprocess_ms,
        "t_end_to_end_ms": t_end_to_end_ms,
        "gpu_mem_reserved_mb": torch.cuda.memory_reserved() / 1024**2,
        "gpu_mem_peak_mb": torch.cuda.max_memory_allocated() / 1024**2,
        "gpu_mem_current_mb": torch.cuda.memory_allocated() / 1024**2,
    }


def main():
    class_model, malig_model, ben_model = generate_model(CLASSIFIER, MALIG_VER, BEN_VER)
    class_model.eval()

    images = collect_images(DATA_DIRS)

    warmup_pool = images[:WARMUP_N]
    for _, _, img_path in warmup_pool:
        run_one(img_path, class_model, malig_model, ben_model)
    print(f"Warmup complete ({len(warmup_pool)} images)")

    fieldnames = [
        "image_id", "class_folder", "route_taken",
        "t_preprocess_ms", "t_classifier_ms", "t_route_ms",
        "t_yolo_ms", "t_postprocess_ms", "t_end_to_end_ms", 
        "gpu_mem_reserved_mb",
        "gpu_mem_peak_mb", "gpu_mem_current_mb",
    ]

    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        total_pool = images[:TOTAL_N]
        
        for fname, class_folder, img_path in total_pool:
            metrics = run_one(img_path, class_model, malig_model, ben_model)
            writer.writerow({"image_id": fname, "class_folder": class_folder, **metrics})
            print(f"{class_folder}/{fname} | route={metrics['route_taken']} | e2e={metrics['t_end_to_end_ms']:.1f}ms")

    print(f"Results saved to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
