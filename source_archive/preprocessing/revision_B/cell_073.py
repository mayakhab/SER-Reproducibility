
# ======================================================
# SER — THIRD DATASET: MELD
# STEP 2: INSPECT ARCHIVE + DOWNLOAD LABELS
# No training, no extraction of large video archive
# ======================================================

import os
import tarfile
import requests
import pandas as pd
from pathlib import Path
# Historical Colab import omitted.

MOUNT = "./workspace"

if not os.path.ismount(MOUNT):
    pass  # Historical Drive mount omitted.

BASE = Path("./workspace/revision")
ROOT = BASE / "third_dataset_MELD"
ARCHIVE = ROOT / "MELD.Raw.tar.gz"

assert ARCHIVE.is_file(), "MELD archive missing"

LABEL_DIR = ROOT / "labels"
LABEL_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("MELD — ARCHIVE INSPECTION")
print("=" * 60)

# Stream only first 30 entries, without unpacking 10 GB.
with tarfile.open(ARCHIVE, mode="r|gz") as tar:
    members = []
    for member in tar:
        members.append({
            "name": member.name,
            "size_MB": round(member.size / 1024**2, 2)
        })
        if len(members) >= 30:
            break

for item in members:
    print(item["name"], "|", item["size_MB"], "MB")

print("\n" + "=" * 60)
print("DOWNLOADING OFFICIAL MELD LABELS")
print("=" * 60)

BASE_URL = (
    "https://raw.githubusercontent.com/"
    "declare-lab/MELD/master/data/MELD/"
)

tables = []

emotion_map = {
    "anger": "angry",
    "disgust": "disgust",
    "fear": "fear",
    "joy": "happy",
    "neutral": "neutral",
    "sadness": "sad"
}

label_to_id = {
    "angry": 0,
    "disgust": 1,
    "fear": 2,
    "happy": 3,
    "neutral": 4,
    "sad": 5
}

for split in ["train", "dev", "test"]:

    filename = f"{split}_sent_emo.csv"
    destination = LABEL_DIR / filename

    if not destination.is_file():
        response = requests.get(
            BASE_URL + filename,
            timeout=120
        )
        response.raise_for_status()
        destination.write_bytes(response.content)

    df = pd.read_csv(destination)

    required = {
        "Dialogue_ID",
        "Utterance_ID",
        "Emotion"
    }
    assert required.issubset(df.columns)

    df["split"] = split
    df["emotion_original"] = (
        df["Emotion"].str.lower().str.strip()
    )
    df["emotion"] = df["emotion_original"].map(
        emotion_map
    )
    df["label_id"] = df["emotion"].map(
        label_to_id
    )

    df["clip_name"] = (
        "dia"
        + df["Dialogue_ID"].astype(str)
        + "_utt"
        + df["Utterance_ID"].astype(str)
        + ".mp4"
    )

    tables.append(df)

all_data = pd.concat(tables, ignore_index=True)

print("Total annotated utterances:", len(all_data))
print("\nOriginal emotion distribution:")
print(
    all_data["emotion_original"]
    .value_counts()
    .to_string()
)

# Remove Surprise only — do not merge it with another emotion.
filtered = all_data[
    all_data["emotion"].notna()
].copy()

filtered["label_id"] = (
    filtered["label_id"].astype(int)
)

assert set(filtered["emotion"]) == set(label_to_id)
assert filtered["label_id"].between(0, 5).all()

print("\n" + "=" * 60)
print("SIX-EMOTION DATASET SUMMARY")
print("=" * 60)

print("Eligible samples:", len(filtered))
print("Excluded Surprise:", len(all_data) - len(filtered))

print("\nSamples by split:")
print(filtered["split"].value_counts().to_string())

print("\nSamples by emotion:")
print(filtered["emotion"].value_counts().to_string())

output = ROOT / "meld_six_emotions_manifest.csv"
filtered.to_csv(output, index=False)

print("\nMELD LABEL AUDIT COMPLETED")
print("Saved:", output)
