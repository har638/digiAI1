"""
============================================================================
DigiSkills 3.0 - Batch 05  |  AIP301 - Artificial Intelligence using Python
Hands-on Exercise No. 1  :  Smart Waste Classification & Recycling Assistant
============================================================================

Topic: Dataset Loading, Exploration, Cleaning, Visualization, Feature
       Engineering and Preparation using Pandas, NumPy, Matplotlib & Seaborn.

This single script performs all 5 Tasks of HOE-1 on the provided
`TrashNet_dataset_Batch-05.csv` file and writes the deliverables to disk:

  * figures/task3_bar_counts.png        (Matplotlib bar chart)
  * figures/task3_seaborn_bytes.png     (Seaborn distribution plot)
  * HOE1_cleaned_metadata.csv           (cleaned, feature-rich dataset)
  * hoe1_run.log                        (full console output of this run)

Run it with:   python3 solution.py
"""

import os
import sys
import textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # headless / server-safe backend
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")

# --------------------------------------------------------------------------
# 0. Locate the dataset (works locally and inside GitHub Actions)
# --------------------------------------------------------------------------
CANDIDATE_PATHS = [
    "TrashNet_dataset_Batch-05.csv",
    "data/TrashNet_dataset_Batch-05.csv",
    "TrashNet_dataset.csv",
    "../data/TrashNet_dataset_Batch-05.csv",
]
DATA_PATH = next((p for p in CANDIDATE_PATHS if os.path.exists(p)), None)
if DATA_PATH is None:
    sys.exit("ERROR: TrashNet_dataset_Batch-05.csv not found. "
             "Place it next to this script or inside a 'data/' folder.")

os.makedirs("figures", exist_ok=True)
print(f"Dataset loaded from : {DATA_PATH}")
print(f"Working directory  : {os.getcwd()}")
print("=" * 72)


# ==========================================================================
# TASK 1 : Dataset Loading and Initial Exploration            (2 Marks)
# ==========================================================================
def task1(df: pd.DataFrame) -> None:
    print("\n" + "#" * 72)
    print("# TASK 1 : Dataset Loading and Initial Exploration")
    print("#" * 72)

    # 1. (Loading is done before calling this function.)
    print("\n[1] Dataset loaded with Pandas -> DataFrame shape:", df.shape)

    # 2. First 10 and last 5 records
    print("\n[2] First 10 records:")
    print(df.head(10).to_string())

    print("\n[2] Last 5 records:")
    print(df.tail(5).to_string())

    # 3. Column names and their data types
    print("\n[3] Column names and data types:")
    dtypes = df.dtypes.reset_index()
    dtypes.columns = ["Column", "Data Type"]
    print(dtypes.to_string(index=False))

    # 4. Statistical summary of numerical columns
    print("\n[4] Statistical summary of numerical columns:")
    print(df.describe().T.to_string())


# ==========================================================================
# TASK 2 : Data Quality and Cleaning                            (2 Marks)
# ==========================================================================
def task2(df: pd.DataFrame):
    print("\n" + "#" * 72)
    print("# TASK 2 : Data Quality and Cleaning")
    print("#" * 72)

    original_shape = df.shape

    # 1. Missing values per column
    print("\n[1] Missing (null) values in each column:")
    missing = df.isnull().sum()
    miss_df = missing.reset_index()
    miss_df.columns = ["Column", "Missing Values"]
    print(miss_df.to_string(index=False))
    print("Total missing cells:", int(missing.sum()))

    # 2. Duplicate records
    dup_mask = df.duplicated(keep="first")
    n_dups = int(dup_mask.sum())
    print(f"\n[2] Fully duplicated records (identical rows): {n_dups}")

    # 2b. (Bonus) duplicate image-file names, if any
    if "file" in df.columns:
        dup_files = int(df["file"].duplicated().sum())
        print(f"    Duplicate 'file' names                   : {dup_files}")

    # 3. Handle missing values & duplicates WITHOUT touching the original df
    cleaned = df.copy()
    # 3a. Drop exact duplicate rows
    cleaned = cleaned.drop_duplicates(keep="first").reset_index(drop=True)
    # 3b. Handle missing values only where they exist
    num_cols = cleaned.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        if cleaned[col].isnull().any():
            cleaned[col] = cleaned[col].fillna(cleaned[col].median())
    obj_cols = cleaned.select_dtypes(include=["object", "str"]).columns
    for col in obj_cols:
        if cleaned[col].isnull().any():
            cleaned[col] = cleaned[col].fillna(cleaned[col].mode().iloc[0])

    # 4. Report shape and number of records removed
    print("\n[4] Shape of original dataset :", original_shape)
    print("    Shape of cleaned dataset :", cleaned.shape)
    removed = original_shape[0] - cleaned.shape[0]
    print(f"    Records removed (duplicates): {removed}")

    return cleaned


# ==========================================================================
# TASK 3 : Waste Category Analysis and Visualization         (2 Marks)
# ==========================================================================
def task3(cleaned: pd.DataFrame) -> None:
    print("\n" + "#" * 72)
    print("# TASK 3 : Waste Category Analysis and Visualization")
    print("#" * 72)

    # 1. Count images per waste category (cls)
    counts = cleaned["cls"].value_counts()
    print("\n[1] Number of images per waste category (cls):")
    cnt_df = counts.reset_index()
    cnt_df.columns = ["Category (cls)", "Image Count"]
    print(cnt_df.to_string(index=False))

    # 2. Matplotlib bar chart
    plt.figure(figsize=(9, 5))
    bars = plt.bar(counts.index, counts.values,
                   color=sns.color_palette("Set2", len(counts)))
    plt.title("Number of Images per Waste Category (TrashNet - Batch 05)")
    plt.xlabel("Waste Category")
    plt.ylabel("Number of Images")
    plt.xticks(rotation=30)
    for b, v in zip(bars, counts.values):
        plt.text(b.get_x() + b.get_width() / 2, v + max(counts.values) * 0.01,
                 str(v), ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig("figures/task3_bar_counts.png", dpi=120)
    plt.close()
    print("\n[2] Bar chart saved -> figures/task3_bar_counts.png")

    # 3. Seaborn visualization of file-size distribution across categories
    plt.figure(figsize=(10, 5.5))
    sns.boxplot(data=cleaned, x="cls", y="bytes", hue="cls",
                palette="Set2", legend=False)
    plt.title("Distribution of Image File Sizes (bytes) across Waste Categories")
    plt.xlabel("Waste Category")
    plt.ylabel("File Size (bytes)")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig("figures/task3_seaborn_bytes.png", dpi=120)
    plt.close()
    print("[3] Seaborn boxplot saved -> figures/task3_seaborn_bytes.png")

    # 4. Highest / lowest categories
    highest = counts.idxmax(), int(counts.max())
    lowest = counts.idxmin(), int(counts.min())
    print("\n[4] Category with HIGHEST number of records : "
          f"{highest[0]} ({highest[1]} images)")
    print(f"    Category with LOWEST  number of records : "
          f"{lowest[0]} ({lowest[1]} images)")


# ==========================================================================
# TASK 4 : Feature Engineering and Numerical Analysis        (2 Marks)
# ==========================================================================
def task4(cleaned: pd.DataFrame) -> pd.DataFrame:
    print("\n" + "#" * 72)
    print("# TASK 4 : Feature Engineering and Numerical Analysis")
    print("#" * 72)

    # 1. file_size_kb from bytes
    cleaned["file_size_kb"] = cleaned["bytes"] / 1024.0

    # 2. aspect_ratio = width / height
    cleaned["aspect_ratio"] = cleaned["width"] / cleaned["height"]

    print("\n[1] New column 'file_size_kb' added (bytes -> kilobytes).")
    print("[2] New column 'aspect_ratio' added (width / height).")

    # 3. NumPy statistics on image file size (in KB)
    sizes_kb = cleaned["file_size_kb"].to_numpy()
    avg = float(np.mean(sizes_kb))
    mn = float(np.min(sizes_kb))
    mx = float(np.max(sizes_kb))
    print("\n[3] NumPy file-size statistics (KB):")
    print(f"    Average : {avg:.2f} KB")
    print(f"    Minimum : {mn:.2f} KB")
    print(f"    Maximum : {mx:.2f} KB")

    # 4. First five records with the new features
    preview_cols = ["file", "cls", "width", "height", "bytes",
                    "file_size_kb", "aspect_ratio"]
    print("\n[4] First five records with new features:")
    print(cleaned[preview_cols].head(5).to_string(index=False))

    return cleaned


# ==========================================================================
# TASK 5 : Prepare and Save the Cleaned Dataset              (2 Marks)
# ==========================================================================
def task5(cleaned: pd.DataFrame) -> None:
    print("\n" + "#" * 72)
    print("# TASK 5 : Prepare and Save the Cleaned Dataset")
    print("#" * 72)

    # 1-2. Select relevant + grouping/split metadata columns
    base_cols = ["file", "cls", "width", "height", "bytes",
                 "file_size_kb", "aspect_ratio"]
    grouping_cols = ["object_group", "photo_group", "trashnet_split",
                     "object_group_trashnet_splits"]
    selected = [c for c in base_cols + grouping_cols if c in cleaned.columns]

    final = cleaned[selected].copy()
    print("\n[1-2] Selected columns for further analysis:")
    print("      ", ", ".join(selected))

    # 3. Save the prepared dataset
    out_csv = "HOE1_cleaned_metadata.csv"
    final.to_csv(out_csv, index=False)
    print(f"\n[3] Saved cleaned dataset -> {out_csv}")

    # 4. First five records and final shape
    print("\n[4] First five records of saved dataset:")
    print(final.head(5).to_string(index=False))
    print("\n     Final shape of saved dataset :", final.shape)
    print("=" * 72)
    print("HOE-1 COMPLETE. Deliverables written to disk.")
    print("=" * 72)


# ==========================================================================
# MAIN
# ==========================================================================
def main() -> None:
    # Load the original dataset (kept unchanged)
    df = pd.read_csv(DATA_PATH)

    task1(df)
    cleaned = task2(df)
    task3(cleaned)
    cleaned = task4(cleaned)
    task5(cleaned)


if __name__ == "__main__":
    main()
