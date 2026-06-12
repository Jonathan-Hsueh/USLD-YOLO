from ultralytics import YOLO
import torch
import torch.nn as nn
import os
from template import SkinTriClassifier
from tensor_transform import get_original_img
import torch.nn.functional as F
import torchvision.models as models

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

"""

DenseNet201 + (YOLOv9n, YOLOv9n)
ResNet50 + (YOLOv10n, YOLOv8n)
EfficientNet33 + (YOLOv11n, YOLOv10n)
SwinTransformer + (YOLOv8n, YOLOv10n)
Base Template + (YOLOv12n, YOLOv10n)
Full Proposed + (YOLOv12n, YOLOv12n)

"""

def generate_model(clfr: str, malig: int, ben: int, num_classes: int = 3): 
    dense_weights = "class_weights/dense201.pt"
    res_weights = "class_weights/resnet50.pt"
    eff_weights = "class_weights/effnetv2.pt"
    swin_weights = "class_weights/swintransformer_n.pt"
    base_weights = "class_weights/basemodel.pt"
    uslc_weights = "class_weights/uslcmodel.pt" 
    
    if clfr == "DenseNet201": 
        class_model = models.densenet201(weights=models.DenseNet201_Weights.DEFAULT)
        class_model.classifier = nn.Linear(class_model.classifier.in_features, num_classes)
        state_dict = torch.load(dense_weights, map_location=device)
        class_model.load_state_dict(state_dict=state_dict)
    elif clfr == "ResNet50":
        class_model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        class_model.fc = nn.Linear(class_model.fc.in_features, num_classes)
        state_dict = torch.load(res_weights, map_location=device)
        class_model.load_state_dict(state_dict=state_dict)
    elif clfr == "EfficientNetV2":
        class_model = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.DEFAULT)
        class_model.classifier[1] = nn.Linear(class_model.classifier[1].in_features, num_classes)
        state_dict = torch.load(eff_weights, map_location=device)
        class_model.load_state_dict(state_dict=state_dict)
    elif clfr == "SwinTransformer":
        class_model = models.swin_t(weights=models.Swin_T_Weights.DEFAULT)
        class_model.head = nn.Linear(class_model.head.in_features, num_classes)
        state_dict = torch.load(swin_weights, map_location=device)
        class_model.load_state_dict(state_dict=state_dict)
    elif clfr == "BaseModel": 
        class_model = SkinTriClassifier(num_classes=num_classes)
        state_dict = torch.load(base_weights, map_location=device)
        class_model.load_state_dict(state_dict=state_dict)
    elif clfr == "USLCModel":
        class_model = SkinTriClassifier(seBool=True, attnBool=True, combined=True, num_classes=num_classes)
        state_dict = torch.load(uslc_weights, map_location=device)
        class_model.load_state_dict(state_dict=state_dict)
    else: 
        raise ValueError(f"Unknown classifier model {clfr}")
    
    class_model.to(device)
    
    yolo8n_ben = "ben_weights/yolo8n.pt"
    yolo8n_mal = "mal_weights/yolo8n.pt"
    yolo9n_ben = "ben_weights//yolo9t.pt"
    yolo9n_mal = "mal_weights/yolo9t.pt"
    yolo10n_ben = "ben_weights//yolo10n.pt"
    yolo10n_mal = "mal_weights/yolo10n.pt"
    yolo11n_ben = "ben_weights//yolo11n.pt"
    yolo11n_mal = "mal_weights/yolo11n.pt"
    yolo12n_ben = "ben_weights//yolo12n.pt"
    yolo12n_mal = "mal_weights/yolo12n.pt"
    
    if malig == 8: 
        malig_model = YOLO(yolo8n_mal)
    elif malig == 9:
        malig_model = YOLO(yolo9n_mal)
    elif malig == 10:
        malig_model = YOLO(yolo10n_mal)
    elif malig == 11:
        malig_model = YOLO(yolo11n_mal)
    elif malig == 12:
        malig_model = YOLO(yolo12n_mal)
    else: 
        raise ValueError(f"Unknown malignant version {malig}")
    
    malig_model.to(device)
    
    if ben == 8: 
        ben_model = YOLO(yolo8n_ben)
    elif ben == 9:
        ben_model = YOLO(yolo9n_ben)
    elif ben == 10:
        ben_model = YOLO(yolo10n_ben)
    elif ben == 11:
        ben_model = YOLO(yolo11n_ben)
    elif ben == 12:
        ben_model = YOLO(yolo12n_ben)
    else: 
        raise ValueError(f"Unknown benign version {malig}")
    
    ben_model.to(device)
    
    return class_model, malig_model, ben_model

def forwarding_system(clfr: str, malig: int, ben: int, img_path: str, img_num: int): 
    import cv2
    import supervision as sv
    
    class_model, malig_model, ben_model = generate_model(clfr, malig, ben)
        
    original_img, IMG = get_original_img(img_path=img_path, device=device)
    
    with torch.no_grad():
        logits = class_model(IMG)
    
    # The logits are a 2D object, and I think the first dimension is the number of imgs in IMG. I think its always 1. 
    probs = F.softmax(logits, dim=1)
    print(probs)
    
    # In a 2D tensor, its rows then columns. D0 is scanning the rows vertical movement. D1 is scanning the columns horizontal movement
    prediction = torch.argmax(probs, dim=1)[0]
    filename = f"detections_img_{img_num}_{clfr}_ben_{ben}_malig_{malig}.jpg"
    
    if prediction == 0: 
        result = ben_model(source=img_path)[0]
        label = "Predicted Benign Lesion"
        print(f"Predicted image {img_num} Benign Lesion")
        
    elif prediction == 1: 
        result = malig_model(source=img_path)[0]
        label = "Predicted Malignant Lesion"
        print(f"Predicted image {img_num} Malignant Lesion")
    else: 
        result = None
        label = "Predicted Null"
        print(f"Predicted image {img_num} Null Lesion")
        sv.plot_image(original_img)
    print(filename)
    
    if result is not None: 
        detections = sv.Detections.from_ultralytics(result)
        box_annotator = sv.BoxAnnotator(thickness=4)
        label_annotator = sv.LabelAnnotator(
            text_scale=1.5,
            text_thickness=1,
            text_position=sv.Position.TOP_LEFT,
            text_padding=4
        )

        if prediction == 0: 
            labels = [
                f"{ben_model.names[int(cls)]} {conf:.2f}"
                for _, _, conf, cls, _, _
                in detections
            ]
        else: 
            labels = []
            for _, _, conf, cls, _, _ in detections: 
                raw_label = f"{malig_model.names[int(cls)]}"
                
                if raw_label == "squamous":
                    corrected_label = "basal"
                elif raw_label == "basal": 
                    corrected_label = "squamous"
                else: 
                    corrected_label = raw_label
                
                labels.append(f"{corrected_label} {conf:.2f}")

        annotated_image = box_annotator.annotate(
            scene=original_img, detections=detections)
        annotated_image = label_annotator.annotate(
            scene=annotated_image, detections=detections, labels=labels)
        sv.plot_image(annotated_image)
        
#        cv2.imwrite(filename=filename, img=annotated_image)         This don't work rip
        
def test_each_model():
    class_names = ['DenseNet201', 'ResNet50', 'EfficientNetV2', 'SwinTransformer', 'BaseModel', 'USLCModel']
    versions = [8, 9, 10, 11, 12, 12]
    for i in range(0, len(class_names)): 
        _1, _2, _3 = generate_model(class_names[i], versions[i], versions[i])
        print(f"Class Model {class_names[i]} and Malignant/Benign Version {versions[i]} is a success")

if __name__ == "__main__": 
    
    """
    ResNet50 + (YOLOv9n, YOLOv9n)
    EfficientNetV2 + (YOLOv10n, YOLOv11n)
    SwinTransformer + (YOLOv11n, YOLOv8n)
    Base Template + (YOLOv8n, YOLOv10n)
    Full Proposed + (YOLOv12n, YOLOv12n)
    """
    
    IMG_PATHS = ["../public/images/melanoma_1.jpg", "../public/images/bkl_1.jpg", "../public/images/vasc_2.jpg", "../public/images/akiec_3.jpg", "../public/images/scc_1.jpg" ]
    i = 4
    forwarding_system(clfr="ResNet50", malig=9, ben=9, img_path=IMG_PATHS[i], img_num=1)
    forwarding_system(clfr="EfficientNetV2", malig=10, ben=11, img_path=IMG_PATHS[i], img_num=1)
    forwarding_system(clfr="SwinTransformer", malig=11, ben=8, img_path=IMG_PATHS[i], img_num=1)
    forwarding_system(clfr="BaseModel", malig=8, ben=10, img_path=IMG_PATHS[i], img_num=1)
    forwarding_system(clfr="USLCModel", malig=12, ben=12, img_path=IMG_PATHS[i], img_num=1)
        
    