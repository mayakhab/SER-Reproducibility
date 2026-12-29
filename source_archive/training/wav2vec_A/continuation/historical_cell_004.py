import os
from pathlib import Path
import pandas as pd
import numpy as np

# ============================================================
# EMOTION MAPS
# ============================================================

CREMA_MAP = {
    "ANG": "angry",
    "DIS": "disgust",
    "FEA": "fear",
    "HAP": "happy",
    "NEU": "neutral",
    "SAD": "sad",
}

RAV_MAP = {
    "01": "neutral",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fear",
    "07": "disgust",
}

# ============================================================
# CREMA-D
# ============================================================

crema_rows = []

crema_files = sorted(
    Path(CREMA_ROOT).rglob("*.wav")
)

for p in crema_files:

    parts = p.stem.split("_")

    if len(parts) < 3:
        continue

    emo_code = parts[2]

    if emo_code not in CREMA_MAP:
        continue

    speaker_id = parts[0]

    crema_rows.append({
        "corpus": "CREMA",
        "filename": p.name,
        "path": str(p),
        "speaker": f"CREMAD_{speaker_id}",
        "emotion": CREMA_MAP[emo_code],
    })

crema_df = pd.DataFrame(crema_rows)

# Remove accidental duplicate filenames if any
crema_df = (
    crema_df
    .sort_values(["filename", "path"])
    .drop_duplicates("filename", keep="first")
    .reset_index(drop=True)
)

# ============================================================
# RAVDESS
# ============================================================

rav_all = sorted(
    Path(RAV_ROOT).rglob("*.wav")
)

# Critical:
# dataset may contain the same files in two folder trees.
# Keep exactly one physical copy for every filename.

rav_unique = {}

for p in rav_all:

    name = p.name

    if name not in rav_unique:
        rav_unique[name] = p
    else:
        # Prefer shortest canonical path
        old = rav_unique[name]

        if len(str(p)) < len(str(old)):
            rav_unique[name] = p


rav_rows = []

for filename, p in sorted(
    rav_unique.items()
):

    parts = p.stem.split("-")

    if len(parts) != 7:
        continue

    emotion_code = parts[2]
    actor = parts[6]

    # exclude calm 02 and surprised 08
    if emotion_code not in RAV_MAP:
        continue

    rav_rows.append({
        "corpus": "RAVDESS",
        "filename": filename,
        "path": str(p),
        "speaker": f"RAVDESS_{actor}",
        "emotion": RAV_MAP[emotion_code],
    })


rav_df = pd.DataFrame(rav_rows)

# ============================================================
# COMBINE
# ============================================================

master_df = pd.concat(
    [
        crema_df,
        rav_df
    ],
    ignore_index=True
)

master_df["sample_key"] = (
    master_df["corpus"].astype(str)
    + "__"
    + master_df["filename"].astype(str)
)

master_df = (
    master_df
    .sort_values("sample_key")
    .reset_index(drop=True)
)

print("=" * 60)
print("CLEAN DATA CHECK")
print("=" * 60)

print("CREMA-D:", len(crema_df))
print("RAVDESS:", len(rav_df))
print("TOTAL:", len(master_df))

print(
    "Speakers:",
    master_df["speaker"].nunique()
)

print(
    "Duplicate sample keys:",
    master_df["sample_key"].duplicated().sum()
)

print("\nEmotion counts:")
print(
    master_df["emotion"]
    .value_counts()
    .sort_index()
)

# ============================================================
# HARD CHECKS
# ============================================================

assert len(crema_df) == 7442, len(crema_df)
assert len(rav_df) == 1056, len(rav_df)
assert len(master_df) == 8498, len(master_df)

assert (
    master_df["speaker"].nunique()
    == 115
)

assert (
    master_df["sample_key"]
    .duplicated()
    .sum()
    == 0
)

print("\n✅ CLEAN METADATA CORRECT")