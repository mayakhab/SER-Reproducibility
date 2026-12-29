
# ============================================================
# SER REVISION — CRITICAL LABEL MAPPING AUDIT
# Original CREMA-D/RAVDESS vs MELD
# READ-ONLY SOURCE AUDIT — NO TRAINING
# ============================================================

import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
pass  # Historical Colab mount omitted.

MOUNT = "./workspace"
if not os.path.ismount(MOUNT):
    pass  # Historical Colab mount omitted.

BASE = Path(MOUNT) / "revision"
MELD = BASE / "third_dataset_MELD"
OUT = MELD / "cross_dataset_evaluation"

EXPECTED = {
    "angry": 0,
    "disgust": 1,
    "fear": 2,
    "happy": 3,
    "neutral": 4,
    "sad": 5
}

print("=" * 65)
print("CRITICAL EMOTION LABEL MAPPING AUDIT")
print("=" * 65)

# 1. Check original preprocessing manifest.
original = pd.read_csv(
    BASE / "preprocessed/ser_cache_index.csv"
)

print("\nORIGINAL CACHE COLUMNS:")
print(original.columns.tolist())

print("\nORIGINAL CACHE EMOTION VALUES:")
print(
    original["emotion"]
    .value_counts(dropna=False)
    .to_string()
)

# 2. Inspect each split without assuming emotion coding.
for split in ["train", "validation", "test"]:
    path = BASE / "training_indices" / f"{split}_indices.csv"

    print("\n" + "-" * 65)
    print(f"ORIGINAL {split.upper()} SPLIT")
    print("-" * 65)

    if not path.exists():
        print("Missing:", path)
        continue

    df = pd.read_csv(path)

    print("Rows:", len(df))
    print("Columns:", df.columns.tolist())

    possible = [
        col for col in df.columns
        if (
            "emotion" in col.lower()
            or "label" in col.lower()
            or "class" in col.lower()
        )
    ]

    for col in possible:
        print(f"\n{col} value counts:")
        print(df[col].value_counts(dropna=False).to_string())

    if "emotion" in df.columns and "label" in df.columns:
        print("\nEmotion-to-label cross-tab:")
        print(pd.crosstab(df["emotion"], df["label"]))

# 3. MELD mapping verification.
meld = pd.read_csv(
    MELD / "meld_test_evaluation_index.csv"
)

print("\n" + "=" * 65)
print("MELD MAPPING")
print("=" * 65)

print(
    pd.crosstab(
        meld["emotion"],
        meld["label_id"]
    ).to_string()
)

meld_ok = all(
    (meld.loc[
        meld["emotion"] == emotion,
        "label_id"
    ] == label).all()
    for emotion, label in EXPECTED.items()
)

print("\nMELD mapping follows EXPECTED:", meld_ok)

# 4. Inspect training metadata files for label maps.
print("\n" + "=" * 65)
print("AVAILABLE TRAINING METADATA")
print("=" * 65)

for folder_name in [
    "cnn_revision_results",
    "lstm_paper_architecture_results",
    "cnnlstm_paper_architecture_results",
    "transformer_paper_architecture_results"
]:
    folder = BASE / folder_name

    print("\n", folder_name)

    if not folder.exists():
        print("  Folder missing")
        continue

    for seed in [42, 123, 2026]:
        seed_dir = folder / f"seed{seed}"

        for filename in ["result.json", "config.json"]:
            file = seed_dir / filename

            if not file.exists():
                continue

            with open(file, "r", encoding="utf-8") as f:
                metadata = json.load(f)

            print(
                f"  seed{seed}/{filename}:",
                list(metadata.keys())
            )

            for key, value in metadata.items():
                if any(
                    word in key.lower()
                    for word in ["label", "class", "emotion", "mapping"]
                ):
                    print(f"    {key}: {value}")

print("\n" + "=" * 65)
print("LABEL MAPPING AUDIT COMPLETED")
print("=" * 65)
