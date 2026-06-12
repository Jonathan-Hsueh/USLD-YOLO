import os
import itertools
import torchvision.transforms as transforms
from torchvision.transforms import InterpolationMode
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import copy
from datetime import datetime

# Assuming these imports work for your models
from template_one import SkinTransClassifier
from template_two import SkinTriClassifier

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Create results directory with timestamp
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
RESULTS_DIR = f'results/ablation_{TIMESTAMP}'
os.makedirs(RESULTS_DIR, exist_ok=True)

NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]
DATA_PATH = "dataset/"
BATCH_SIZE = 8
EPOCHS = 1

# Online Augmentations
def get_transform(aug_level: str):
    val_transform = transforms.Compose([
        transforms.Resize(256, interpolation=InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=NORM_MEAN, std=NORM_STD),
    ])
    
    if aug_level == 'none':
        train_transform = transforms.Compose([
            transforms.Resize(256, interpolation=InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=NORM_MEAN, std=NORM_STD),
        ])
        
    elif aug_level == 'partial':
        train_transform = transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.85, 1.0), ratio=(0.95, 1.05),
                                         interpolation=InterpolationMode.BICUBIC),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=90, interpolation=InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize(mean=NORM_MEAN, std=NORM_STD),
        ])
        
    elif aug_level == 'full':
        train_transform = transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0), ratio=(0.9, 1.1),
                                         interpolation=InterpolationMode.BICUBIC),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=180, interpolation=InterpolationMode.BILINEAR),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
            transforms.RandomAffine(degrees=0, shear=10),
            transforms.GaussianBlur(kernel_size=(3, 7), sigma=(0.1, 2.0)),
            transforms.ToTensor(),
            transforms.Normalize(mean=NORM_MEAN, std=NORM_STD),
            transforms.RandomErasing(p=0.3, scale=(0.02, 0.2), ratio=(0.3, 3.3)),
        ])
    else:
        raise ValueError(f"Unknown augmentation level: {aug_level}")
    
    return train_transform, val_transform

# Optimizer Configurations
def get_optimizer(model, opt_config: str):
    if opt_config == 'original':
        optimizer = optim.SGD(model.parameters(), lr=0.001)
        scheduler = None  # No scheduler
        criterion = nn.CrossEntropyLoss()
        
    elif opt_config == 'adamw':
        optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS * 100) 
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        
    else:
        raise ValueError(f"Unknown optimizer config: {opt_config}")
    
    return optimizer, scheduler, criterion

# Make Model
def get_model(model_name: str, num_classes: int):
    if model_name == 'Base':
        model = SkinTriClassifier(num_classes=num_classes)
    elif model_name == 'tBase':
        model = SkinTransClassifier(num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    return model.to(device)

# Make Data Loader
def get_data_loaders(train_transform, val_transform):
    from torchvision.datasets import ImageFolder
    from torch.utils.data import DataLoader
    
    train_dataset = ImageFolder(DATA_PATH + 'train', transform=train_transform)
    val_dataset = ImageFolder(DATA_PATH + 'valid', transform=val_transform)
    test_dataset = ImageFolder(DATA_PATH + 'test', transform=val_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
    
    num_classes = len(train_dataset.classes)
    class_names = train_dataset.classes
    
    return train_loader, val_loader, test_loader, num_classes, class_names

# Trainer
def train_and_evaluate(config: dict):
    model_name = config['model_name']
    opt_config = config['opt_config']
    aug_level = config['aug_level']
    
    config_name = f"{model_name}_{opt_config}_{aug_level}"
    
    print(f"\n{'='*70}")
    print(f"Configuration: {config_name}")
    print(f"  Model: {model_name}")
    print(f"  Optimizer: {opt_config}")
    print(f"  Augmentation: {aug_level}")
    print(f"{'='*70}")
    
    train_transform, val_transform = get_transform(aug_level)
    train_loader, val_loader, test_loader, num_classes, class_names = get_data_loaders(train_transform, val_transform)
    
    model = get_model(model_name, num_classes)
    optimizer, scheduler, criterion = get_optimizer(model, opt_config)
    
    train_loss_list = []
    val_loss_list = []
    accuracy_list = []
    lr_list = []
    
    best_accuracy = 0
    best_epoch = 0
    best_model_state = None
    
    # Early stopping
    patience = 5
    patience_counter = 0
    best_val_loss = float('inf')
    
    for epoch in range(EPOCHS):
        model.train()
        epoch_train_losses = []
        
        for step, (X_batch, y_batch) in enumerate(train_loader):
            X_batch = X_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)
            
            optimizer.zero_grad()
            output = model(X_batch)
            
            if isinstance(output, tuple):
                output = output[0]
            
            loss = criterion(output, y_batch)
            loss.backward()
            
            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            if scheduler is not None:
                scheduler.step()
            
            epoch_train_losses.append(loss.item())
            train_loss_list.append(loss.item())
            
            if (step + 1) % 200 == 0:
                current_lr = optimizer.param_groups[0]['lr']
                print(f"  Epoch {epoch+1}/{EPOCHS} | Step {step+1}/{len(train_loader)} | "
                      f"Loss: {loss.item():.4f} | LR: {current_lr:.2e}")
        
        current_lr = optimizer.param_groups[0]['lr']
        lr_list.append(current_lr)
        
        model.eval()
        val_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(device, non_blocking=True)
                y_batch = y_batch.to(device, non_blocking=True)
                
                output = model(X_batch)
                if isinstance(output, tuple):
                    output = output[0]
                
                loss = criterion(output, y_batch)
                val_loss += loss.item()
                
                predicted = torch.argmax(output, dim=1)
                total += y_batch.size(0)
                correct += (predicted == y_batch).sum().item()
        
        val_loss_epoch = val_loss / len(val_loader)
        accuracy = correct / total
        
        val_loss_list.append(val_loss_epoch)
        accuracy_list.append(accuracy)
        
        print(f"  Epoch {epoch+1}/{EPOCHS} | Val Loss: {val_loss_epoch:.4f} | "
              f"Accuracy: {accuracy:.4f} | LR: {current_lr:.2e}")
        
        # Track best model
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_epoch = epoch + 1
            best_model_state = copy.deepcopy(model.state_dict())
        
        # Early stopping check
        if val_loss_epoch < best_val_loss:
            best_val_loss = val_loss_epoch
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  Early stopping triggered at epoch {epoch+1}")
                break
    
    # Testing
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(device, non_blocking=True)
            
            output = model(X_batch)
            if isinstance(output, tuple):
                output = output[0]
            
            predicted = torch.argmax(output, dim=1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(y_batch.numpy())
    
    from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report, f1_score
    import matplotlib.pyplot as plt
    
    cm = confusion_matrix(all_labels, all_preds)
    test_accuracy = np.mean(np.array(all_preds) == np.array(all_labels))
    f1 = f1_score(all_labels, all_preds, average='weighted')
    report = classification_report(all_labels, all_preds, target_names=class_names)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(cmap='Blues', ax=ax)
    plt.title(f'{config_name}\nTest Acc: {test_accuracy:.4f} | F1: {f1:.4f}')
    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/{config_name}_confusion_matrix.png', dpi=150)
    plt.close()
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    window = min(50, len(train_loss_list) // 10)
    if window > 1:
        smoothed_loss = pd.Series(train_loss_list).rolling(window=window, min_periods=1).mean()
        axes[0].plot(smoothed_loss, alpha=0.8)
    else:
        axes[0].plot(train_loss_list, alpha=0.8)
    axes[0].set_title('Training Loss')
    axes[0].set_xlabel('Step')
    axes[0].set_ylabel('Loss')
    
    axes[1].plot(val_loss_list, 'o-', color='orange')
    axes[1].set_title('Validation Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].axvline(x=best_epoch-1, color='green', linestyle='--', label=f'Best: Epoch {best_epoch}')
    axes[1].legend()
    
    axes[2].plot(accuracy_list, 'o-', color='green')
    axes[2].set_title('Validation Accuracy')
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('Accuracy')
    axes[2].axhline(y=best_accuracy, color='red', linestyle='--', label=f'Best: {best_accuracy:.4f}')
    axes[2].legend()
    
    plt.suptitle(config_name)
    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/{config_name}_training_curves.png', dpi=150)
    plt.close()
    
    torch.save(best_model_state, f'{RESULTS_DIR}/{config_name}_weights.pt')
    
    # Save CSV metrics
    pd.DataFrame({'train_loss': train_loss_list}).to_csv(f'{RESULTS_DIR}/{config_name}_train_loss.csv', index=False)
    pd.DataFrame({'val_loss': val_loss_list, 'accuracy': accuracy_list}).to_csv(f'{RESULTS_DIR}/{config_name}_val_metrics.csv', index=False)
    
    # Clean up
    del model
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    
    return {
        'config_name': config_name,
        'model_name': model_name,
        'opt_config': opt_config,
        'aug_level': aug_level,
        'best_epoch': best_epoch,
        'best_val_accuracy': best_accuracy,
        'test_accuracy': test_accuracy,
        'f1_score': f1,
        'final_val_loss': val_loss_list[-1] if val_loss_list else None,
        'min_val_loss': min(val_loss_list) if val_loss_list else None,
        'classification_report': report,
        'epochs_trained': len(val_loss_list),
    }

# Run the study
def run_ablation_study():
    model_names = ['Base', 'tBase']
    opt_configs = ['original', 'adamw']
    aug_levels = ['none', 'partial', 'full']
    
    all_configs = list(itertools.product(model_names, opt_configs, aug_levels))
    total_configs = len(all_configs)
    
    print(f"\n{'#'*70}")
    print(f"ABLATION STUDY - {total_configs} CONFIGURATIONS")
    print(f"Results will be saved to: {RESULTS_DIR}")
    print(f"{'#'*70}")
    
    all_results = []
    
    for idx, (model_name, opt_config, aug_level) in enumerate(all_configs):
        print(f"\n[{idx+1}/{total_configs}] Starting configuration...")
        
        config = {
            'model_name': model_name,
            'opt_config': opt_config,
            'aug_level': aug_level,
        }
        
        try:
            results = train_and_evaluate(config)
            all_results.append(results)
        except Exception as e:
            print(f"ERROR in {config}: {e}")
            import traceback
            traceback.print_exc()
            all_results.append({
                'config_name': f"{model_name}_{opt_config}_{aug_level}",
                'model_name': model_name,
                'opt_config': opt_config,
                'aug_level': aug_level,
                'best_epoch': None,
                'best_val_accuracy': None,
                'test_accuracy': None,
                'f1_score': None,
                'error': str(e),
            })
    
   
    summary_df = pd.DataFrame(all_results)
    summary_df.to_csv(f'{RESULTS_DIR}/ablation_summary.csv', index=False)
    
    with open(f'{RESULTS_DIR}/ablation_report.txt', 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("ABLATION STUDY RESULTS\n")
        f.write(f"Timestamp: {TIMESTAMP}\n")
        f.write(f"Epochs: {EPOCHS} | Batch Size: {BATCH_SIZE}\n")
        f.write("=" * 80 + "\n\n")
        
        f.write("SUMMARY TABLE (sorted by Test Accuracy)\n")
        f.write("-" * 80 + "\n")
        f.write(f"{'Config':<35} {'Val Acc':<12} {'Test Acc':<12} {'F1':<10} {'Best Ep':<10}\n")
        f.write("-" * 80 + "\n")
        
        sorted_results = sorted(all_results, key=lambda x: x.get('test_accuracy') or 0, reverse=True)
        
        for r in sorted_results:
            if r.get('test_accuracy') is not None:
                f.write(f"{r['config_name']:<35} {r['best_val_accuracy']:.4f}       "
                        f"{r['test_accuracy']:.4f}       {r['f1_score']:.4f}     {r['best_epoch']}\n")
            else:
                f.write(f"{r['config_name']:<35} ERROR\n")
        
        f.write("-" * 80 + "\n\n")
        
        f.write("FACTOR ANALYSIS\n")
        f.write("=" * 80 + "\n\n")
        
        f.write("BY OPTIMIZER:\n")
        for opt in opt_configs:
            subset = [r for r in all_results if r.get('opt_config') == opt and r.get('test_accuracy')]
            if subset:
                avg_acc = np.mean([r['test_accuracy'] for r in subset])
                avg_f1 = np.mean([r['f1_score'] for r in subset])
                f.write(f"  {opt:<15} Avg Test Acc: {avg_acc:.4f} | Avg F1: {avg_f1:.4f}\n")
        f.write("\n")
        
        f.write("BY AUGMENTATION:\n")
        for aug in aug_levels:
            subset = [r for r in all_results if r.get('aug_level') == aug and r.get('test_accuracy')]
            if subset:
                avg_acc = np.mean([r['test_accuracy'] for r in subset])
                avg_f1 = np.mean([r['f1_score'] for r in subset])
                f.write(f"  {aug:<15} Avg Test Acc: {avg_acc:.4f} | Avg F1: {avg_f1:.4f}\n")
        f.write("\n")
        
        f.write("BY MODEL:\n")
        for model in model_names:
            subset = [r for r in all_results if r.get('model_name') == model and r.get('test_accuracy')]
            if subset:
                avg_acc = np.mean([r['test_accuracy'] for r in subset])
                avg_f1 = np.mean([r['f1_score'] for r in subset])
                f.write(f"  {model:<15} Avg Test Acc: {avg_acc:.4f} | Avg F1: {avg_f1:.4f}\n")
        f.write("\n")
        
        if sorted_results and sorted_results[0].get('test_accuracy'):
            best = sorted_results[0]
            f.write("=" * 80 + "\n")
            f.write(f"BEST CONFIGURATION: {best['config_name']}\n")
            f.write(f"  Test Accuracy: {best['test_accuracy']:.4f}\n")
            f.write(f"  F1 Score: {best['f1_score']:.4f}\n")
            f.write(f"  Best Epoch: {best['best_epoch']}\n")
            f.write("=" * 80 + "\n\n")
        
        f.write("\nDETAILED CLASSIFICATION REPORTS\n")
        f.write("=" * 80 + "\n")
        for r in sorted_results:
            if r.get('classification_report'):
                f.write(f"\n{r['config_name']}\n")
                f.write("-" * 40 + "\n")
                f.write(r['classification_report'])
                f.write("\n")
    
    # Generate comparison visualization
    import matplotlib.pyplot as plt
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    opt_data = {}
    for opt in opt_configs:
        subset = [r for r in all_results if r.get('opt_config') == opt and r.get('test_accuracy')]
        if subset:
            opt_data[opt] = [r['test_accuracy'] for r in subset]
    if opt_data:
        axes[0].boxplot(opt_data.values(), labels=opt_data.keys())
        axes[0].set_title('Test Accuracy by Optimizer')
        axes[0].set_ylabel('Test Accuracy')
    
    aug_data = {}
    for aug in aug_levels:
        subset = [r for r in all_results if r.get('aug_level') == aug and r.get('test_accuracy')]
        if subset:
            aug_data[aug] = [r['test_accuracy'] for r in subset]
    if aug_data:
        axes[1].boxplot(aug_data.values(), labels=aug_data.keys())
        axes[1].set_title('Test Accuracy by Augmentation')
        axes[1].set_ylabel('Test Accuracy')
    
    model_data = {}
    for model in model_names:
        subset = [r for r in all_results if r.get('model_name') == model and r.get('test_accuracy')]
        if subset:
            model_data[model] = [r['test_accuracy'] for r in subset]
    if model_data:
        axes[2].boxplot(model_data.values(), labels=model_data.keys())
        axes[2].set_title('Test Accuracy by Model')
        axes[2].set_ylabel('Test Accuracy')
    
    plt.suptitle('Ablation Study: Factor Comparison')
    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/factor_comparison.png', dpi=150)
    plt.close()
    
    print(f"\n{'#'*70}")
    print(f"ABLATION STUDY COMPLETE")
    print(f"Results saved to: {RESULTS_DIR}")
    print(f"{'#'*70}")
    
    return all_results

if __name__ == "__main__":
    results = run_ablation_study()