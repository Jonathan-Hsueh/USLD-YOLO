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
        vals = entry["metrics/mAP50(B)"].tolist()
        
        # cover the zeros in case early stopping occured in some folds
        if len(vals) < 500:
            generated_elements = [0 for i in range(500 - len(vals))]
            vals.extend(generated_elements)
            
        df_fold[f'fold{i + 1}'] = vals
        
    # replace zeros so they get skipped from the mean calculation
    df_no_zeros = df_fold.replace(0, np.nan)
    df_out[f'yolo{v}'] = df_no_zeros.mean(axis=1)

OUT = "OUT.csv"
df_out.to_csv(OUT, index=False)