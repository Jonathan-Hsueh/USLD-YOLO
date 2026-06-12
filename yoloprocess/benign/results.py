import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

df_out = pd.DataFrame()

versions = [8, 9, 10, 11, 12]

for v in versions: 
    df_fold = pd.DataFrame()
    for i in range(5):
        PATH = f"yolo{v}/fold{i + 1}.csv"
        entry = pd.read_csv(PATH)
        prec_list = entry["metrics/precision(B)"].tolist()
        rec_list = entry["metrics/recall(B)"].tolist()
        mAP50_list = entry["metrics/mAP50(B)"].tolist()
        mAP95_list = entry["metrics/mAP50-95(B)"].tolist()
            
        vals = [max(prec_list), max(rec_list), max(mAP50_list), max(mAP95_list)]
        
        df_fold[f'fold{i + 1}'] = vals
        
    # replace zeros so they get skipped from the mean calculation
    df_out[f'yolo{v}'] = df_fold.mean(axis=1)

OUT = "values.csv"
df_out.to_csv(OUT, index=False)

# Best are  YOLOv10n and YOLOv12n