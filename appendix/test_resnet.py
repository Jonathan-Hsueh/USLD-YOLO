import torchvision.models as models
import os
import torch
import torch.nn.functional as F
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

from tensor_transform import (
    get_original_img,
    print_tensor_transform
)
num_classes = 4

img_path = "../../public/images/melanoma.jpg"
original_img, x = get_original_img(img_path, device)

model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, num_classes)

logits = model(x)

print(logits)

probabilities = F.softmax(logits, dim=1)
print(probabilities)

