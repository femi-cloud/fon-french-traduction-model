"""Génère data/demo/demo_train.csv : 20 phrases du train (courtes, longues, moyennes) pour le diagnostic."""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd

from src.paths import DEMO_DIR, SPLITS_DIR

SRC = SPLITS_DIR / "train_split.csv"
FON_COL, FR_COL = "fon", "fr"  # adjust if the column names differ

df = pd.read_csv(SRC).dropna(subset=[FON_COL, FR_COL])
df["n_words"] = df[FON_COL].str.split().str.len()
df = df[df["n_words"] >= 3]  # skip trivial fragments

short = df.nsmallest(40, "n_words").sample(6, random_state=0)
long_ = df.nlargest(40, "n_words").sample(6, random_state=0)
rest = df.drop(short.index.union(long_.index)).sample(8, random_state=0)

demo = pd.concat([short, long_, rest])[[FON_COL, FR_COL]]
demo.columns = ["fon", "fr"]
demo.to_csv(DEMO_DIR / "demo_train.csv", index=False, encoding="utf-8")
print(demo.to_string())