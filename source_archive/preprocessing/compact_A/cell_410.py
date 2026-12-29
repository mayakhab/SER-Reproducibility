# ============================================================
# STEP 5 — PRECOMPUTE & CACHE LOG-MEL FEATURES
# ============================================================

import os
import hashlib
import numpy as np
import pandas as pd
import librosa
from tqdm.auto import tqdm

# نفس إعدادات الـ preprocessing التي سنستخدمها
SAMPLE_RATE = 16000
DURATION = 4.0
MAX_SAMPLES = int(SAMPLE_RATE * DURATION)

N_MELS = 64
N_FFT = 1024
HOP_LENGTH = 256

CACHE_DIR = "./workspace/ser_logmel_cache"
os.makedirs(CACHE_DIR, exist_ok=True)

# استخدم كل الداتا مرة واحدة
master_df = pd.read_csv("./workspace/master_split_clean.csv")

print("Total files to process:", len(master_df))


def make_cache_path(row):
    # corpus + filename gives stable unique key
    key = f"{row['corpus']}__{row['filename']}"

    safe_name = hashlib.md5(
        key.encode("utf-8")
    ).hexdigest()

    return os.path.join(
        CACHE_DIR,
        safe_name + ".npy"
    )


def extract_logmel(audio_path):

    audio, _ = librosa.load(
        audio_path,
        sr=SAMPLE_RATE,
        mono=True
    )

    # Trim
    if len(audio) > MAX_SAMPLES:
        audio = audio[:MAX_SAMPLES]

    # Pad
    elif len(audio) < MAX_SAMPLES:
        audio = np.pad(
            audio,
            (0, MAX_SAMPLES - len(audio))
        )

    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        power=2.0
    )

    logmel = librosa.power_to_db(
        mel,
        ref=np.max
    )

    # Per-utterance normalization
    mean = logmel.mean()
    std = logmel.std() + 1e-8

    logmel = (
        logmel - mean
    ) / std

    return logmel.astype(np.float32)


# ============================================================
# CACHE EVERYTHING
# ============================================================

errors = []

for _, row in tqdm(
    master_df.iterrows(),
    total=len(master_df),
    desc="Extracting Log-Mel"
):

    cache_path = make_cache_path(row)

    # Skip if already processed
    if os.path.exists(cache_path):
        continue

    try:

        feature = extract_logmel(
            row["path"]
        )

        np.save(
            cache_path,
            feature
        )

    except Exception as e:

        errors.append({
            "path": row["path"],
            "error": str(e)
        })


print("\n===================================")
print("CACHE SUMMARY")
print("===================================")

cached_files = [
    f for f in os.listdir(CACHE_DIR)
    if f.endswith(".npy")
]

print("Cached features:", len(cached_files))
print("Errors:", len(errors))

if errors:
    print("\nFirst errors:")
    for err in errors[:10]:
        print(err)


# ============================================================
# INSPECT ONE FEATURE
# ============================================================

sample_row = master_df.iloc[0]

sample_cache = make_cache_path(
    sample_row
)

sample_feature = np.load(
    sample_cache
)

print("\nExample feature shape:")
print(sample_feature.shape)

print(
    "Min:",
    sample_feature.min(),
    "Max:",
    sample_feature.max()
)

print(
    "Mean:",
    sample_feature.mean(),
    "Std:",
    sample_feature.std()
)