import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

V10_PATH = "v10.csv"
V12_PATH = "v12.csv"

paths = [V10_PATH, V12_PATH]
model = ["YOLOv10n", "YOLOv12n"]


for j in range(0, len(paths)): 
    df = pd.read_csv(paths[j])

    precs = df["precision"].tolist()
    recs = df["recall"].tolist()
    map50s = df["map50"].tolist()
    map95s = df["map95"].tolist()

    precs = np.array(precs)
    recs = np.array(recs)
    map50s = np.array(map50s)
    map95s = np.array(map95s)

    epochs = np.linspace(0, 500, 500)

    versions = [map50s, recs, precs, map95s]
    colors = ["purple", "magenta" , "cyan", "orange",]
    labels = ["mAP50(B)", "Recall(B)", "Precision(B)", "mAP50:95(B)"]

    for i in range(len(versions)): 
        plt.plot(epochs, versions[i], color=colors[i],  linestyle='-', label=labels[i])

    title = "Performance Plots of " + model[j] + " Benign."
    plt.xlabel('Epochs')
    plt.ylabel('Metric Values')
    plt.title(title)
    plt.legend()
    plt.gca().locator_params(axis='x', nbins=20)
    plt.gca().locator_params(axis='y', nbins=10)

    plt.grid(True, alpha=0.5)
    plt.show()
