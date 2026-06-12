from torchvision import transforms
import torch
import matplotlib.pyplot as plt
from PIL import Image

transform_original = transforms.Compose([
    transforms.Resize(384),                
    transforms.CenterCrop(336),            
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

def get_original_img(img_path, device):
    original_img = Image.open(img_path).convert("RGB")
    x = transform_original(original_img).unsqueeze(0).to(device)  # [1, 3, 224, 224]
    return original_img, x
def get_transform(img_path, device):
    img = Image.open(img_path).convert("RGB")
    x = transform_original(img).unsqueeze(0).to(device)  # [1, 3, 224, 224]
    return x

def denormalize(tensor):
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        return tensor * std + mean

def print_tensor_transform(x, original_img):
# Function to denormalize for display
    # Convert tensor to PIL image for display
    x_cpu = x.squeeze().cpu()  # [3, 224, 224]
    x_denorm = denormalize(x_cpu).clamp(0, 1)  # Bring back to [0,1] range
    img_tensor_display = transforms.ToPILImage()(x_denorm)

    # Plot side by side
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(original_img)
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(img_tensor_display)
    plt.title("Transformed Tensor")
    plt.axis("off")

    plt.tight_layout()
    plt.show()