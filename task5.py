"""DigiSkills HOE-1 - Task 5: Prepare and Save the Cleaned Dataset.

Run with: python task5.py > task5_output.txt
The final file is saved next to this script as HOE1_cleaned_metadata.csv.
"""
from pathlib import Path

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
        "Place TrashNet_dataset_Batch-05.csv next to task5.py or in data/."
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


original = pd.read_csv(DATA_PATH)
original_snapshot = original.copy(deep=True)
cleaned = clean_copy(original)
cleaned["file_size_kb"] = cleaned["bytes"] / 1024.0
cleaned["aspect_ratio"] = cleaned["width"] / cleaned["height"]

base_columns = [
    "file", "cls", "width", "height", "bytes", "file_size_kb", "aspect_ratio"
]
grouping_columns = [
    "object_group", "photo_group", "trashnet_split",
    "object_group_trashnet_splits",
]
selected_columns = [
    column for column in base_columns + grouping_columns if column in cleaned.columns
]
final = cleaned[selected_columns].copy()
output_path = BASE_DIR / "HOE1_cleaned_metadata.csv"
final.to_csv(output_path, index=False)

# Read the saved file back so the displayed output describes the actual deliverable.
saved = pd.read_csv(output_path)
print(f"Dataset loaded from: {DATA_PATH.name}")
print("\n" + "#" * 72)
print("# TASK 5 : Prepare and Save the Cleaned Dataset")
print("#" * 72)
print("\n[1-2] Columns retained for the next exercise:")
for column in selected_columns:
    print("  -", column)
print("\n[3] Saved cleaned dataset:", output_path.name)
print("\n[4] First five records of the saved dataset:")
print(saved.head(5).to_string(index=False))
print("\nFinal shape of saved dataset:", saved.shape)
print("Original DataFrame remains unchanged:", original.equals(original_snapshot))
