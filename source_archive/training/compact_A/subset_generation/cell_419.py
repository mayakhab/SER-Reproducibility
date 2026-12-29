# ============================================================
# REBUILD FINAL CLEAN SER DATASET + FIXED SPLITS + SUBSETS
# ============================================================

# Install dependencies using requirements.in before execution.

import os
import glob
import random
import zipfile
import numpy as np
import pandas as pd
import torch
import kagglehub

from sklearn.model_selection import train_test_split

# ============================================================
# SETTINGS
# ============================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("Device:", "cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# 1. DOWNLOAD DATASETS
# ============================================================

crema_path = kagglehub.dataset_download(
    "ejlok1/cremad"
)

ravdess_path = kagglehub.dataset_download(
    "uwrfkaggler/ravdess-emotional-speech-audio"
)

print("\nCREMA-D:", crema_path)
print("RAVDESS:", ravdess_path)


# ============================================================
# 2. CREMA-D FILES
# ============================================================

crema_wavs = glob.glob(
    os.path.join(
        crema_path,
        "**",
        "*.wav"
    ),
    recursive=True
)

print("\nCREMA-D raw WAV:", len(crema_wavs))


# ============================================================
# 3. UNIQUE RAVDESS FILES ONLY
# Ignore duplicated audio_speech_actors_01-24 copy
# ============================================================

ravdess_unique_wavs = []

for actor_num in range(1, 25):

    actor_folder = os.path.join(
        ravdess_path,
        f"Actor_{actor_num:02d}"
    )

    actor_files = glob.glob(
        os.path.join(
            actor_folder,
            "*.wav"
        )
    )

    ravdess_unique_wavs.extend(
        actor_files
    )

print(
    "RAVDESS unique speech WAV:",
    len(ravdess_unique_wavs)
)


# ============================================================
# 4. RAVDESS METADATA
# Keep only six common emotions
# ============================================================

ravdess_emotion_map = {
    "01": "neutral",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fear",
    "07": "disgust"
}

ravdess_rows = []

for path in ravdess_unique_wavs:

    filename = os.path.basename(path)

    parts = (
        filename
        .replace(".wav", "")
        .split("-")
    )

    emotion_code = parts[2]
    actor_id = parts[6]

    if emotion_code not in ravdess_emotion_map:
        continue

    ravdess_rows.append({
        "path": path,
        "corpus": "RAVDESS",
        "speaker_id": f"RAVDESS_{actor_id}",
        "emotion": ravdess_emotion_map[emotion_code],
        "filename": filename
    })

ravdess_df = pd.DataFrame(
    ravdess_rows
)


# ============================================================
# 5. CREMA-D METADATA
# ============================================================

crema_emotion_map = {
    "ANG": "angry",
    "DIS": "disgust",
    "FEA": "fear",
    "HAP": "happy",
    "NEU": "neutral",
    "SAD": "sad"
}

crema_rows = []

for path in crema_wavs:

    filename = os.path.basename(path)

    parts = (
        filename
        .replace(".wav", "")
        .split("_")
    )

    speaker = parts[0]
    emotion_code = parts[2]

    if emotion_code not in crema_emotion_map:
        continue

    crema_rows.append({
        "path": path,
        "corpus": "CREMA-D",
        "speaker_id": f"CREMAD_{speaker}",
        "emotion": crema_emotion_map[emotion_code],
        "filename": filename
    })

crema_df = pd.DataFrame(
    crema_rows
)


# ============================================================
# 6. COMBINE CLEAN DATASET
# ============================================================

ser_df = pd.concat(
    [
        crema_df,
        ravdess_df
    ],
    ignore_index=True
)

print("\n====================================")
print("CLEAN DATASET")
print("====================================")

print("CREMA-D:", len(crema_df))
print("RAVDESS:", len(ravdess_df))
print("TOTAL:", len(ser_df))

print("\nSpeakers:", ser_df["speaker_id"].nunique())

print("\nEmotion counts:")
print(
    ser_df["emotion"]
    .value_counts()
    .sort_index()
)

print("\nDuplicate paths:",
      ser_df["path"].duplicated().sum())

print(
    "Duplicate corpus + filename:",
    ser_df.duplicated(
        subset=["corpus", "filename"]
    ).sum()
)

assert len(crema_df) == 7442
assert len(ravdess_df) == 1056
assert len(ser_df) == 8498
assert ser_df["path"].duplicated().sum() == 0


# Save clean metadata
ser_df.to_csv(
    "./workspace/ser_metadata_clean.csv",
    index=False
)


# ============================================================
# 7. SPEAKER-INDEPENDENT SPLIT
# ============================================================

rng = np.random.default_rng(SEED)

speaker_to_split = {}

for corpus in sorted(
    ser_df["corpus"].unique()
):

    speakers = np.array(
        sorted(
            ser_df.loc[
                ser_df["corpus"] == corpus,
                "speaker_id"
            ].unique()
        )
    )

    rng.shuffle(speakers)

    n = len(speakers)

    n_train = round(n * 0.64)
    n_val = round(n * 0.16)

    train_speakers = speakers[
        :n_train
    ]

    val_speakers = speakers[
        n_train:
        n_train + n_val
    ]

    test_speakers = speakers[
        n_train + n_val:
    ]

    for spk in train_speakers:
        speaker_to_split[spk] = "train"

    for spk in val_speakers:
        speaker_to_split[spk] = "validation"

    for spk in test_speakers:
        speaker_to_split[spk] = "test"

    print(f"\n{corpus}")
    print("Train speakers:", len(train_speakers))
    print("Validation speakers:", len(val_speakers))
    print("Test speakers:", len(test_speakers))


master_df = ser_df.copy()

master_df["split"] = (
    master_df["speaker_id"]
    .map(speaker_to_split)
)

train_df = master_df[
    master_df["split"] == "train"
].copy()

val_df = master_df[
    master_df["split"] == "validation"
].copy()

test_df = master_df[
    master_df["split"] == "test"
].copy()


print("\n====================================")
print("FIXED SPLIT")
print("====================================")

print("TRAIN:", len(train_df))
print("VALIDATION:", len(val_df))
print("TEST:", len(test_df))
print("TOTAL:", len(master_df))


# ============================================================
# 8. VERIFY ZERO SPEAKER LEAKAGE
# ============================================================

train_speakers = set(
    train_df["speaker_id"]
)

val_speakers = set(
    val_df["speaker_id"]
)

test_speakers = set(
    test_df["speaker_id"]
)

print("\nSpeaker leakage:")

print(
    "Train ∩ Validation:",
    len(train_speakers & val_speakers)
)

print(
    "Train ∩ Test:",
    len(train_speakers & test_speakers)
)

print(
    "Validation ∩ Test:",
    len(val_speakers & test_speakers)
)

assert len(train_df) == 5402
assert len(val_df) == 1406
assert len(test_df) == 1690

assert len(
    train_speakers & val_speakers
) == 0

assert len(
    train_speakers & test_speakers
) == 0

assert len(
    val_speakers & test_speakers
) == 0


master_df.to_csv(
    "./workspace/master_split_clean.csv",
    index=False
)

val_df.to_csv(
    "./workspace/validation_fixed.csv",
    index=False
)

test_df.to_csv(
    "./workspace/test_fixed.csv",
    index=False
)


# ============================================================
# 9. CREATE FIXED NESTED SUBSETS
#
# 400 ⊂ 800 ⊂ 1200 ⊂ 2000
#     ⊂ 3000 ⊂ 4000 ⊂ 5402
# ============================================================

train_df = (
    train_df
    .reset_index(drop=True)
    .copy()
)

train_df["stratify_key"] = (
    train_df["emotion"].astype(str)
    + "__"
    + train_df["corpus"].astype(str)
)


def stratified_subset(
    df,
    n,
    seed=42
):

    if n >= len(df):
        return (
            df.copy()
            .reset_index(drop=True)
        )

    subset, _ = train_test_split(
        df,
        train_size=n,
        random_state=seed,
        stratify=df["stratify_key"]
    )

    return subset.reset_index(
        drop=True
    )


# Largest -> smallest
train_4000 = stratified_subset(
    train_df,
    4000,
    SEED
)

train_3000 = stratified_subset(
    train_4000,
    3000,
    SEED
)

train_2000 = stratified_subset(
    train_3000,
    2000,
    SEED
)

train_1200 = stratified_subset(
    train_2000,
    1200,
    SEED
)

train_800 = stratified_subset(
    train_1200,
    800,
    SEED
)

train_400 = stratified_subset(
    train_800,
    400,
    SEED
)

train_5402 = (
    train_df.copy()
    .reset_index(drop=True)
)


subsets = {
    400: train_400,
    800: train_800,
    1200: train_1200,
    2000: train_2000,
    3000: train_3000,
    4000: train_4000,
    5402: train_5402
}


# ============================================================
# 10. VERIFY NESTING
# ============================================================

assert set(
    train_400["path"]
).issubset(
    set(train_800["path"])
)

assert set(
    train_800["path"]
).issubset(
    set(train_1200["path"])
)

assert set(
    train_1200["path"]
).issubset(
    set(train_2000["path"])
)

assert set(
    train_2000["path"]
).issubset(
    set(train_3000["path"])
)

assert set(
    train_3000["path"]
).issubset(
    set(train_4000["path"])
)

assert set(
    train_4000["path"]
).issubset(
    set(train_5402["path"])
)

print("\n✅ NESTING VERIFIED")
print(
    "400 ⊂ 800 ⊂ 1200 ⊂ 2000 "
    "⊂ 3000 ⊂ 4000 ⊂ 5402"
)


# ============================================================
# 11. REMOVE HELPER COLUMN + SAVE
# ============================================================

for size, df in subsets.items():

    clean_df = df.copy()

    if "stratify_key" in clean_df.columns:

        clean_df = clean_df.drop(
            columns=["stratify_key"]
        )

    clean_df.to_csv(
        f"./workspace/train_{size}.csv",
        index=False
    )


print("\nSubset sizes:")

for size in subsets:

    check_df = pd.read_csv(
        f"./workspace/train_{size}.csv"
    )

    print(
        size,
        ":",
        len(check_df)
    )


# ============================================================
# 12. ZIP EVERYTHING
# ============================================================

files_to_zip = [
    "./workspace/ser_metadata_clean.csv",
    "./workspace/master_split_clean.csv",
    "./workspace/train_400.csv",
    "./workspace/train_800.csv",
    "./workspace/train_1200.csv",
    "./workspace/train_2000.csv",
    "./workspace/train_3000.csv",
    "./workspace/train_4000.csv",
    "./workspace/train_5402.csv",
    "./workspace/validation_fixed.csv",
    "./workspace/test_fixed.csv"
]

ZIP_PATH = (
    "./workspace/"
    "SER_FINAL_SPLITS.zip"
)

with zipfile.ZipFile(
    ZIP_PATH,
    "w",
    zipfile.ZIP_DEFLATED
) as z:

    for path in files_to_zip:

        z.write(
            path,
            arcname=os.path.basename(path)
        )


print("\n====================================")
print("✅ EVERYTHING REBUILT")
print("====================================")

print("ZIP:", ZIP_PATH)
print("Device:", "cuda" if torch.cuda.is_available() else "cpu")