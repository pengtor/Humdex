import pandas as pd
import ast
from collections import Counter
from pathlib import Path

df = pd.read_csv("data/raw/fma_metadata/tracks.csv", header=[0, 1], index_col=0)
print(df.shape)

is_small = df[("set", "subset")] == "small"
small = df[is_small]
print(small.shape)

