import pandas as pd
df = pd.read_parquet("submission.parquet")
df.to_csv("submission (2).csv", index=False)
