import torchvision.transforms as transforms
from model import SkinCancerClassifier
import torch
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]

image_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=NORM_MEAN, std=NORM_STD)
])

from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

DATA_PATH = "../class_dataset/"

train_dataset = ImageFolder(DATA_PATH + 'train', transform=image_transform)
val_dataset = ImageFolder(DATA_PATH + 'valid', transform=image_transform)
test_dataset = ImageFolder(DATA_PATH + 'test', transform=image_transform)

# 0 = Benign
# 1 = Malignant
# 2 = Normal

print(train_dataset.class_to_idx)

BATCH_SIZE = 8

train_loader = DataLoader(dataset=train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(dataset=val_dataset, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(dataset=test_dataset, batch_size=BATCH_SIZE, shuffle=False)

import torch.optim as optim
import numpy as np
import copy

dataset = test_loader.dataset
num_classes = len(dataset.classes)

model = SkinCancerClassifier(num_classes=num_classes).to(device)

optimizer = optim.SGD(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

epochs = 3

train_loss_list = []
val_loss_list = []
accuracy_list = []

top_accuracy = 0
top_epoch = 0
top_model = {}

for epoch in range(epochs):
    model.train()
    
    # Trainloader yiels batches, so have your X and y batch in a parenthesis
    step_losses = []
    for step, (X_batch, y_batch) in enumerate(train_loader):
        # bring to device
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)
        
        # zero grad
        optimizer.zero_grad()
        
        # forward pass
        output = model(X_batch)[0]
        
        # calculate loss
        loss = criterion(output, y_batch)
        
        # backwards pass
        loss.backward()
        
        # update gradient
        optimizer.step()
        
        step_losses.append(loss.item())
        train_loss_list.append(loss.item())
        
        if (step + 1) % 500 == 0 or (step + 1) == len(train_loader):
            avg_loss = np.mean(step_losses)
            print(f"Step {step + 1}/{len(train_loader)} - Avg Train Loss")
            step_losses = []
    
    # Run validation
    model.eval()
    val_loss = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            
            # Forward
            output = model(X_batch)[0]
            
            # Calculate loss
            loss = criterion(output, y_batch)
            val_loss += loss.item()
            
            predicted = torch.argmax(output, dim=1)
            
            total += y_batch.size(0)
            correct += (predicted == y_batch).sum().item()
    
    accuracy = correct / total
    if accuracy > top_accuracy:
        top_accuracy = accuracy
        top_model = copy.deepcopy(model.state_dict())
        top_epoch = epoch
    val_loss_epoch = val_loss / len(val_loader)
    val_loss_list.append(val_loss_epoch)
    accuracy_list.append(accuracy)
    print(f"Validation loss {val_loss_epoch:.4f}, Accuracy: {accuracy}")
    
torch.save(top_model, 'results/weights.pt')

TRAIN_LOSS_OUT = "results/train_loss.csv"
VAL_LOSS_OUT =  "results/val_loss.csv"
ACCURACY_OUT = "results/accuracy.csv"

import pandas as pd

tl_df = pd.DataFrame(train_loss_list, columns=["Train Loss"])
vl_df = pd.DataFrame(val_loss_list, columns=["Val Loss"])
ac_df = pd.DataFrame(accuracy_list, columns=["Accuracy"])

tl_df.to_csv(TRAIN_LOSS_OUT, index=False)
vl_df.to_csv(VAL_LOSS_OUT, index=False)
ac_df.to_csv(ACCURACY_OUT, index=False)

# Make the confusion matrix

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

model_test = SkinCancerClassifier(num_classes=num_classes).to(device)
model.load_state_dict(torch.load('results/weights.pt'))
model.eval()

all_preds = []
all_labels = []

with torch.no_grad():
    for X_batch, y_batch in test_loader:
        X_batch = X_batch.to(device)
        
        output = model(X_batch)[0]
        predicted = torch.argmax(output, dim=1)
        
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(y_batch.numpy())
        
class_names = ['Benign', 'Malignant', 'Normal']
cm = confusion_matrix(all_labels, all_preds)

disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
disp.plot(cmap='Blues')
plt.title('Unified SL Classification Confusion Matrix')
plt.savefig('results/confusion_matrix.png')

from sklearn.metrics import classification_report

print(classification_report(all_labels, all_preds, target_names=class_names))