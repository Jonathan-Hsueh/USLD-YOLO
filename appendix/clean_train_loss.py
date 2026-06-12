import pandas as pd

df = pd.read_csv("results/tAll_train_loss.csv")

values = df.iloc[:, 0].values

chunk_size = 908
means = [values[i: i + chunk_size].mean() for i in range(0, len(values), chunk_size)]

OUTPUT_CSV = "tALL_trainloss.csv"
output_df = pd.DataFrame(means, columns=[df.columns[0]])
output_df.to_csv(OUTPUT_CSV, index=False)
