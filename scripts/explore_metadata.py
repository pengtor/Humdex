import pandas as pd
import ast
from collections import Counter
from pathlib import Path

df = pd.read_csv("data/raw/fma_metadata/tracks.csv")
print(df.shape)
