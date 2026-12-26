"""DigiSkills HOE-1 - Task 1: Dataset Loading and Initial Exploration.

Run with: python task1.py > task1_output.txt
Place TrashNet_dataset_Batch-05.csv next to this script (or in data/).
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
        "Place TrashNet_dataset_Batch-05.csv next to task1.py or in data/."
    )

# Load the original dataset; no records are changed in this task.
df = pd.read_csv(DATA_PATH)
print(f"Dataset loaded from: {DATA_PATH.name}")
print(f"Dataset shape: {df.shape}")

print("\n" + "#" * 72)
print("# TASK 1 : Dataset Loading and Initial Exploration")
print("#" * 72)

# Key columns keep the console preview readable in a screenshot.  The complete
# column list and numerical summary are displayed below.
preview_columns = [
    column for column in
    ["file", "cls", "number", "width", "height", "bytes", "trashnet_split"]
    if column in df.columns
]
print("\n[2] First 10 records (key columns shown for readability):")
print(df.head(10)[preview_columns].to_string(index=False))

print("\n[2] Last 5 records (key columns shown for readability):")
print(df.tail(5)[preview_columns].to_string(index=False))

print("\n[3] All column names and their data types:")
dtypes = df.dtypes.reset_index()
dtypes.columns = ["Column", "Data Type"]
print(dtypes.to_string(index=False))

print("\n[4] Statistical summary of numerical columns:")
numerical = df.select_dtypes(include=[np.number])
print(numerical.describe().T.to_string())
