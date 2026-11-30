"""Vérifie les doublons exacts (côté fon) entre le train et le test."""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd

from src.paths import SPLITS_DIR

train = pd.read_csv(SPLITS_DIR / "train_split.csv")
test = pd.read_csv(SPLITS_DIR / "test_split.csv")

col = "fon"
train_set = set(train[col].astype(str).str.strip())
dups = test[col].astype(str).str.strip().isin(train_set)
print(f"{dups.sum()} / {len(test)} test sentences also appear in train ({100 * dups.mean():.1f}%)")
