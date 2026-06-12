import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import mplcursors

TRAIN_PATH = "classifier/tAll_trainloss.csv"
VAL_PATH = "classifier/tAll_valloss.csv"

paths = [TRAIN_PATH, VAL_PATH]
cols = ['Train Loss', 'Val Loss']
labels = ['Training Loss', 'Validation Loss']



for j in range(0, len(paths)): 
    df = pd.read_csv(paths[j])

    vals = df[cols[j]].tolist()

    vals = np.array(vals)

    epochs = np.linspace(0, 100, 100)

    plt.plot(epochs, vals, color="purple",  linestyle='-', label=labels[j])

    title = "Performance Plot of " + labels[j] + " of Unified Skin Lesion CLassifier."
    plt.xlabel('Epochs')
    plt.ylabel(labels[j])
    plt.title(title)
    plt.legend()
    plt.gca().locator_params(axis='x', nbins=20)
    plt.gca().locator_params(axis='y', nbins=10)

    plt.grid(True, alpha=0.5)
    c2 = mplcursors.cursor(hover=True)

    # Connect to the "add" event to customize the annotation
    @c2.connect("add")
    def _(sel):
        # Change the background color of the annotation box
        sel.annotation.get_bbox_patch().set(fc="white")
        # Change the color and style of the connecting arrow
        sel.annotation.arrow_patch.set(arrowstyle="simple", fc="white", alpha=.5)



    plt.show()
