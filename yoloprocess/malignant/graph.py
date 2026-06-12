import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

DF_PATH = "runtime_res.csv"

df = pd.read_csv(DF_PATH)

v8 = df["yolo8"].tolist()
v9 = df["yolo9"].tolist()
v10 = df["yolo10"].tolist()
v11 = df["yolo11"].tolist()
v12 = df["yolo12"].tolist()

v8 = np.array(v8)
v9 = np.array(v9)
v10 = np.array(v10)
v11 = np.array(v11)
v12 = np.array(v12)

epochs = np.linspace(0, 500, 500)

versions = [v8, v9, v10, v11, v12]
colors = ["red", "blue", "green", "yellow", "purple"]
labels = ["YOLOv8", "YOLOv9", "YOLOv10", "YOLOv11", "YOLOv12"]

for i in range(len(versions)): 
    plt.plot(epochs, versions[i], color=colors[i],  linestyle='-', label=labels[i])

plt.xlabel('Epochs')
plt.ylabel('mAP50')
plt.title('Training Comparisons of YOLO Models')
plt.legend()
plt.grid(True)
plt.show()
