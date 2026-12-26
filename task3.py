"""DigiSkills HOE-1 - Task 3: Waste Category Analysis and Visualization.

Run with: python task3.py > task3_output.txt
The two charts are saved inside the figures/ folder next to this script.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent
candidates = [
    BASE_DIR / "TrashNet_dataset_Batch-05.csv",
    BASE_DIR / "data" / "TrashNet_dataset_Batch-05.csv",
    BASE_DIR / "TrashNet_dataset.csv",
]
DATA_PATH = next((path for path in candidates if path.exists()), None)
if DATA_PATH is None:
    raise FileNotFoundError(
        "Place TrashNet_dataset_Batch-05.csv next to task3.py or in data/."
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
counts = cleaned["cls"].value_counts()
figures_dir = BASE_DIR / "figures"
figures_dir.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid")

print(f"Dataset loaded from: {DATA_PATH.name}")
print("\n" + "#" * 72)
print("# TASK 3 : Waste Category Analysis and Visualization")
print("#" * 72)

print("\n[1] Number of images per waste category (cls):")
category_counts = counts.reset_index()
category_counts.columns = ["Category (cls)", "Image Count"]
print(category_counts.to_string(index=False))

print("\n[2] Creating the Matplotlib bar chart...")
plt.figure(figsize=(9, 5))
bars = plt.bar(
    counts.index,
    counts.values,
    color=sns.color_palette("Set2", len(counts)),
)
plt.title("Number of Images per Waste Category (TrashNet - Batch 05)")
plt.xlabel("Waste Category")
plt.ylabel("Number of Images")
plt.xticks(rotation=30)
for bar, value in zip(bars, counts.values):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        value + max(counts.values) * 0.01,
        str(value),
        ha="center",
        va="bottom",
        fontsize=9,
    )
plt.tight_layout()
bar_path = figures_dir / "task3_bar_counts.png"
plt.savefig(bar_path, dpi=120)
plt.close()
print("Saved:", bar_path.relative_to(BASE_DIR))

print("\n[3] Creating the Seaborn file-size distribution plot...")
plt.figure(figsize=(10, 5.5))
sns.boxplot(
    data=cleaned,
    x="cls",
    y="bytes",
    hue="cls",
    palette="Set2",
    legend=False,
)
plt.title("Distribution of Image File Sizes (bytes) across Waste Categories")
plt.xlabel("Waste Category")
plt.ylabel("File Size (bytes)")
plt.xticks(rotation=30)
plt.tight_layout()
box_path = figures_dir / "task3_seaborn_bytes.png"
plt.savefig(box_path, dpi=120)
plt.close()
print("Saved:", box_path.relative_to(BASE_DIR))

print("\n[4] Highest and lowest categories:")
print(f"Highest: {counts.idxmax()} ({int(counts.max())} images)")
print(f"Lowest:  {counts.idxmin()} ({int(counts.min())} images)")
