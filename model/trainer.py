import os
import torchvision.transforms as transforms
from torchvision.transforms import InterpolationMode
import torch
import torch.nn as nn
import pandas as pd
from template_one import SkinTransClassifier
from template_two import SkinTriClassifier

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs('results', exist_ok=True)

NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]

# Dynamic Composing of Online Augmentations
    # RandomResizedCrop, Horizontal and Vertical Flip, Rotation, Color Jitter, Shear, Gaussian Blur, Random Erasing
    # (Gessert et al., 2020), (He et al., 2019 - bag of tricks), (Perez et al., 2018), 
    # (2024) dermoscopy study https://www.sciencedirect.com/science/article/pii/S0169260723006521 
    # Tschandl et al. (2019), ImageNet-C robustness benchmarks, (Zhong et al., 2020)
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0), ratio=(0.9, 1.1),
                                  interpolation=InterpolationMode.BICUBIC),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomRotation(degrees=180, interpolation=InterpolationMode.BILINEAR),
    transforms.ColorJitter(
        brightness=0.2,   
        contrast=0.2,     
        saturation=0.2,   
        hue=0.02          
    ),
    transforms.RandomAffine(degrees=0, shear=10),
    transforms.GaussianBlur(kernel_size=(3, 7), sigma=(0.1, 2.0)),
    transforms.ToTensor(),
    transforms.Normalize(mean=NORM_MEAN, std=NORM_STD),
    transforms.RandomErasing(p=0.3, scale=(0.02, 0.2), ratio=(0.3, 3.3)),
])

val_transform = transforms.Compose([
    transforms.Resize(256, interpolation=InterpolationMode.BICUBIC),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=NORM_MEAN, std=NORM_STD),
])

from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

DATA_PATH = "dataset/"

train_dataset = ImageFolder(DATA_PATH + 'train', transform=train_transform)
val_dataset = ImageFolder(DATA_PATH + 'valid', transform=val_transform)
test_dataset = ImageFolder(DATA_PATH + 'test', transform=val_transform)

# 0 = Benign
# 1 = Malignant
# 2 = Normal

print(train_dataset.class_to_idx)

BATCH_SIZE = 8

train_loader = DataLoader(dataset=train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(dataset=val_dataset, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(dataset=test_dataset, batch_size=BATCH_SIZE, shuffle=False)

def get_model(model_name, num_classes):
    """Initialize a model by name and modify the final layer for our number of classes."""
    if model_name == 'Base':
        model = SkinTriClassifier(num_classes=num_classes)
    elif model_name == 'Attention':
        model = SkinTriClassifier(num_classes=num_classes, attnBool=True)
    elif model_name == 'Combined':
        model = SkinTriClassifier(num_classes=num_classes, combined=True)
    elif model_name == 'All':
        model = SkinTriClassifier(num_classes=num_classes, attnBool=True, seBool=True, combined=True)
    elif model_name == 'tBase':
        model = SkinTransClassifier(num_classes=num_classes)
    elif model_name == 'tAttention':
        model = SkinTransClassifier(num_classes=num_classes, attnBool=True)
    elif model_name == 'tCombined':
        model = SkinTransClassifier(num_classes=num_classes, combined=True)
    elif model_name == 'tAll':
        model = SkinTransClassifier(num_classes=num_classes, attnBool=True, seBool=True, combined=True)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    return model.to(device)

import torch.optim
import numpy as np
import copy

dataset = test_loader.dataset
num_classes = len(dataset.classes)
class_names = ['Benign', 'Malignant', 'Normal']

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
import matplotlib.pylab as plt

def train_and_evaluate(model, model_name, epochs=3):
    """Train and evaluate a single model."""
    print(f"\n{'='*60}")
    print(f"Training {model_name}")
    print(f"{'='*60}")
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    
    train_loss_list = []
    val_loss_list = []
    accuracy_list = []
    
    top_accuracy = 0
    top_epoch = 0
    top_model = {}
    
    for epoch in range(epochs):
        model.train()
        step_losses = []
        
        for step, (X_batch, y_batch) in enumerate(train_loader):
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            
            optimizer.zero_grad()
            output = model(X_batch)
            
            # Handle models that return tuples (like some inception models)
            if isinstance(output, tuple):
                output = output[0]
            
            loss = criterion(output, y_batch)
            loss.backward()
            optimizer.step()
            scheduler.step()
            
            step_losses.append(loss.item())
            train_loss_list.append(loss.item())
            
            if (step + 1) % 500 == 0 or (step + 1) == len(train_loader):
                avg_loss = np.mean(step_losses)
                print(f"Epoch {epoch+1} - Step {step + 1}/{len(train_loader)} - Avg Train Loss: {avg_loss:.4f}")
                step_losses = []
        
        # Validation
        model.eval()
        val_loss = 0
        correct = 0
        total = 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)
                
                output = model(X_batch)
                if isinstance(output, tuple):
                    output = output[0]
                
                loss = criterion(output, y_batch)
                val_loss += loss.item()
                
                predicted = torch.argmax(output, dim=1)
                total += y_batch.size(0)
                correct += (predicted == y_batch).sum().item()
        
        accuracy = correct / total
        if accuracy > top_accuracy:
            top_accuracy = accuracy
            top_model = copy.deepcopy(model.state_dict())
            top_epoch = epoch + 1 
        
        val_loss_epoch = val_loss / len(val_loader)
        val_loss_list.append(val_loss_epoch)
        accuracy_list.append(accuracy)
        print(f"Epoch {epoch+1} - Validation Loss: {val_loss_epoch:.4f}, Accuracy: {accuracy:.4f}")
    
    # Save best model weights
    weights_path = f'results/{model_name}_weights.pt'
    torch.save(top_model, weights_path)
    
    # Save training metrics
    tl_df = pd.DataFrame(train_loss_list, columns=["Train Loss"])
    vl_df = pd.DataFrame(val_loss_list, columns=["Val Loss"])
    ac_df = pd.DataFrame(accuracy_list, columns=["Accuracy"])
    
    tl_df.to_csv(f'results/{model_name}_train_loss.csv', index=False)
    vl_df.to_csv(f'results/{model_name}_val_loss.csv', index=False)
    ac_df.to_csv(f'results/{model_name}_accuracy.csv', index=False)
    
    # Load best model and evaluate on test set
    model.load_state_dict(top_model)
    model.eval()
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(device)
            
            output = model(X_batch)
            if isinstance(output, tuple):
                output = output[0]
            
            predicted = torch.argmax(output, dim=1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(y_batch.numpy())
    
    # Generate confusion matrix and classification report
    cm = confusion_matrix(all_labels, all_preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(cmap='Blues')
    plt.title(f'{model_name} Classification Confusion Matrix')
    plt.savefig(f'results/{model_name}_confusion_matrix.png')
    plt.close()
    report = classification_report(all_labels, all_preds, target_names=class_names)
    
    return {
        'model_name': model_name,
        'best_epoch': top_epoch,
        'best_accuracy': top_accuracy,
        'classification_report': report,
        'train_loss_list': train_loss_list,
        'val_loss_list': val_loss_list,
        'accuracy_list': accuracy_list
    }

MODEL_NAMES = [
    'Base',
#    'Combined',
#    'Attention',
#    'All',
    'tBase',
#    'tCombined',
#    'tAttention',
#    'tAll'
]

EPOCHS = 10

all_results = []

for model_name in MODEL_NAMES:
    try:
        model = get_model(model_name, num_classes)
        results = train_and_evaluate(model, model_name, epochs=EPOCHS)
        all_results.append(results)
        
        # Free up memory
        del model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        
    except Exception as e:
        print(f"Error training {model_name}: {e}")
        all_results.append({
            'model_name': model_name,
            'best_epoch': None,
            'best_accuracy': None,
            'classification_report': f"Error: {str(e)}",
            'train_loss_list': [],
            'val_loss_list': [],
            'accuracy_list': []
        })

# Save comprehensive results to a text file
with open('results/all_models_results.txt', 'w') as f:
    f.write("=" * 80 + "\n")
    f.write("SKIN CANCER CLASSIFICATION - ALL MODELS RESULTS\n")
    f.write("=" * 80 + "\n\n")
    
    # Summary table
    f.write("SUMMARY TABLE\n")
    f.write("-" * 60 + "\n")
    f.write(f"{'Model Name':<20} {'Best Epoch':<15} {'Best Accuracy':<15}\n")
    f.write("-" * 60 + "\n")
    
    for result in all_results:
        if result['best_accuracy'] is not None:
            f.write(f"{result['model_name']:<20} {result['best_epoch']:<15} {result['best_accuracy']:.4f}\n")
        else:
            f.write(f"{result['model_name']:<20} {'N/A':<15} {'N/A':<15}\n")
            
        f.write(result['classification_report'])
        f.write("\n")
    
    f.write("-" * 60 + "\n\n")