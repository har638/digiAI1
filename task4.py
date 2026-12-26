"""DigiSkills HOE-1 - Task 4: Feature Engineering and Numerical Analysis.

Run with: python task4.py > task4_output.txt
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
        "Place TrashNet_dataset_Batch-05.csv next to task4.py or in data/."
    )


def clean_copy(data: pd.DataFrame) -> pd.DataFrame:
    """Make the same cleaned copy used in Task 2 without changing the input."""
    cleaned = data.copy().drop_duplicates(keep="first").reset_index(drop=True)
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


cleaned = clean_copy(pd.read_csv(DATA_PATH))

# Create the two requested features.
cleaned["file_size_kb"] = cleaned["bytes"] / 1024.0
cleaned["aspect_ratio"] = cleaned["width"] / cleaned["height"]

print(f"Dataset loaded from: {DATA_PATH.name}")
print("\n" + "#" * 72)
print("# TASK 4 : Feature Engineering and Numerical Analysis")
print("#" * 72)
print("\n[1] Created file_size_kb = bytes / 1024")
print("[2] Created aspect_ratio = width / height")

# Use NumPy for the requested numerical calculations.
sizes_bytes = cleaned["bytes"].to_numpy(dtype=float)
sizes_kb = cleaned["file_size_kb"].to_numpy(dtype=float)
print("\n[3] NumPy image file-size statistics:")
print(f"Average: {np.mean(sizes_bytes):.2f} bytes ({np.mean(sizes_kb):.2f} KB)")
print(f"Minimum: {np.min(sizes_bytes):.2f} bytes ({np.min(sizes_kb):.2f} KB)")
print(f"Maximum: {np.max(sizes_bytes):.2f} bytes ({np.max(sizes_kb):.2f} KB)")

preview_columns = [
    "file", "cls", "width", "height", "bytes", "file_size_kb", "aspect_ratio"
]
print("\n[4] First five records with the new features:")
print(cleaned[preview_columns].head(5).to_string(index=False))
