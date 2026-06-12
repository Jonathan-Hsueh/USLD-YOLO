import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

df_v10 = pd.DataFrame()
df_v12 = pd.DataFrame()

versions = [10, 12]

for v in versions: 
    df_prec = pd.DataFrame()
    df_rec = pd.DataFrame()
    df_50 = pd.DataFrame()
    df_95 = pd.DataFrame()
    for i in range(5):
        PATH = f"yolo{v}/fold{i + 1}.csv"
        entry = pd.read_csv(PATH)
        prec_list = entry["metrics/precision(B)"].tolist()
        rec_list = entry["metrics/recall(B)"].tolist()
        mAP50_list = entry["metrics/mAP50(B)"].tolist()
        mAP95_list = entry["metrics/mAP50-95(B)"].tolist()
        
        # cover the zeros in case early stopping occured in some folds
        if len(prec_list) < 500:
            generated_elements = [0 for i in range(500 - len(prec_list))]
            prec_list.extend(generated_elements)
            print("Preclist less than 500")
            
        df_prec[f'fold{i + 1}'] = prec_list
        
        # cover the zeros in case early stopping occured in some folds
        if len(rec_list) < 500:
            generated_elements = [0 for i in range(500 - len(rec_list))]
            rec_list.extend(generated_elements)
            print("Reclist less than 500")
            
        df_rec[f'fold{i + 1}'] = rec_list
        
        # cover the zeros in case early stopping occured in some folds
        if len(mAP50_list) < 500:
            generated_elements = [0 for i in range(500 - len(mAP50_list))]
            mAP50_list.extend(generated_elements)
            print("50 less than 500")
            
        df_50[f'fold{i + 1}'] = mAP50_list
        
        # cover the zeros in case early stopping occured in some folds
        if len(mAP95_list) < 500:
            generated_elements = [0 for i in range(500 - len(mAP95_list))]
            mAP95_list.extend(generated_elements)
            print("95 less than 500")
            
        df_95[f'fold{i + 1}'] = mAP95_list
        
    # replace zeros so they get skipped from the mean calculation
    df_prec.replace(0, np.nan, inplace=True)
    df_rec.replace(0, np.nan, inplace=True)
    df_50.replace(0, np.nan, inplace=True)
    df_95.replace(0, np.nan, inplace=True)
    
    if v == 10: 
        df_v10['precision'] = df_prec.mean(axis=1)
        df_v10['recall'] = df_rec.mean(axis=1)
        df_v10['map50'] = df_50.mean(axis=1)
        df_v10['map95'] = df_95.mean(axis=1)
    else:
        df_v12['precision'] = df_prec.mean(axis=1)
        df_v12['recall'] = df_rec.mean(axis=1)
        df_v12['map50'] = df_50.mean(axis=1)
        df_v12['map95'] = df_95.mean(axis=1)

OUT_10 = "v10.csv"
OUT_12 = "v12.csv"
df_v10.to_csv(OUT_10, index=False)
df_v12.to_csv(OUT_12, index=False)