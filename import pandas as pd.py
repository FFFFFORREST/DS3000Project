import pandas as pd

df = pd.read_csv("spotify_data clean.csv")  # 或 track_data_final.csv

print(df.columns)
print(df.head())