"""DigiSkills HOE-1 - Task 2: Data Quality and Cleaning.

Run with: python task2.py > task2_output.txt
The original DataFrame is never modified; cleaning is done on a copy.
"""
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
candidates = [
    BASE_DIR / "TrashNet_dataset_Batch-05.csv",
    BASE_DIR / "data" / "TrashNet_dataset_Batch-05.csv",
    BASE_DIR / "TrashNet_dataset.csv",
]
DATA_PATH = next((path for path in candidates if path.exists()), None)
if DATA_PATH is None:
    raise FileNotFoundError(
        "Place TrashNet_dataset_Batch-05.csv next to task2.py or in data/."
    )


def clean_copy(data: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy, leaving the input DataFrame untouched."""
    cleaned = data.copy()
    cleaned = cleaned.drop_duplicates(keep="first").reset_index(drop=True)

    for column in cleaned.columns:
        if not cleaned[column].isna().any():
            continue
        if pd.api.types.is_numeric_dtype(cleaned[column]):
            median = cleaned[column].median()
            if not pd.isna(median):
                cleaned[column] = cleaned[column].fillna(median)
        else:
            modes = cleaned[column].mode(dropna=True)
            if not modes.empty:
                cleaned[column] = cleaned[column].fillna(modes.iloc[0])
            else:
                cleaned[column] = cleaned[column].fillna("Unknown")
    return cleaned


original = pd.read_csv(DATA_PATH)
original_snapshot = original.copy(deep=True)
original_shape = original.shape
cleaned = clean_copy(original)

print(f"Dataset loaded from: {DATA_PATH.name}")
print("\n" + "#" * 72)
print("# TASK 2 : Data Quality and Cleaning")
print("#" * 72)

print("\n[1] Missing values in each column:")
missing = original.isna().sum().reset_index()
missing.columns = ["Column", "Missing Values"]
print(missing.to_string(index=False))
print("Total missing cells:", int(original.isna().sum().sum()))

print("\n[2] Duplicate records:")
print("Fully duplicated rows:", int(original.duplicated().sum()))
if "file" in original.columns:
    print("Duplicate file names:", int(original["file"].duplicated().sum()))

print("\n[3] Cleaning performed on a copy of the original dataset:")
print("- Exact duplicate rows removed (first occurrence retained)")
print("- Missing numerical values filled with column medians, where present")
print("- Missing non-numeric values filled with column modes, where present")

print("\n[4] Shape and records removed:")
print("Original dataset shape:", original_shape)
print("Cleaned dataset shape:", cleaned.shape)
print("Records removed:", original_shape[0] - cleaned.shape[0])
print("Original DataFrame remains unchanged:", original.equals(original_snapshot))
