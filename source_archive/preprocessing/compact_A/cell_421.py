# ============================================================
# CREATE LOG-MEL CACHE FOR ALL 8498 FILES
# ============================================================

# Install dependencies using requirements.in before execution.

import os
import hashlib
import numpy as np
import pandas as pd
import librosa

from tqdm.auto import tqdm

# ============================================================
# FIXED PREPROCESSING CONFIG
# ============================================================

SAMPLE_RATE = 16000
DURATION = 4.0
MAX_SAMPLES = int(
    SAMPLE_RATE * DURATION
)

N_MELS = 64
N_FFT = 1024
HOP_LENGTH = 256

CACHE_DIR = (
    "./workspace/ser_logmel_cache"
)

os.makedirs(
    CACHE_DIR,
    exist_ok=True
)

master_df = pd.read_csv(
    "./workspace/master_split_clean.csv"
)

print(
    "Total samples:",
    len(master_df)
)


# ============================================================
# UNIQUE CACHE NAME
# ============================================================

def get_cache_path(row):

    key = (
        f"{row['corpus']}__"
        f"{row['filename']}"
    )

    cache_name = hashlib.md5(
        key.encode("utf-8")
    ).hexdigest()

    return os.path.join(
        CACHE_DIR,
        cache_name + ".npy"
    )


# ============================================================
# AUDIO -> LOG-MEL
# ============================================================

def extract_logmel(
    audio_path
):

    audio, _ = librosa.load(
        audio_path,
        sr=SAMPLE_RATE,
        mono=True
    )

    # Trim
    if len(audio) > MAX_SAMPLES:

        audio = audio[
            :MAX_SAMPLES
        ]

    # Pad
    elif len(audio) < MAX_SAMPLES:

        audio = np.pad(
            audio,
            (
                0,
                MAX_SAMPLES
                - len(audio)
            )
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

    std = (
        logmel.std()
        + 1e-8
    )

    logmel = (
        logmel - mean
    ) / std

    return logmel.astype(
        np.float32
    )


# ============================================================
# CACHE
# ============================================================

errors = []

for _, row in tqdm(
    master_df.iterrows(),
    total=len(master_df),
    desc="Creating Log-Mel cache"
):

    cache_path = get_cache_path(
        row
    )

    if os.path.exists(
        cache_path
    ):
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
            "file":
                row["filename"],

            "path":
                row["path"],

            "error":
                str(e)
        })


# ============================================================
# VERIFY
# ============================================================

cached_files = [
    f
    for f in os.listdir(
        CACHE_DIR
    )
    if f.endswith(".npy")
]

print("\n==============================")
print("CACHE RESULTS")
print("==============================")

print(
    "Cached features:",
    len(cached_files)
)

print(
    "Errors:",
    len(errors)
)


if len(errors) > 0:

    print(
        "\nFirst errors:"
    )

    for error in errors[:10]:
        print(error)


# ============================================================
# CHECK SHAPES
# ============================================================

shapes = set()

for i in range(
    min(
        100,
        len(master_df)
    )
):

    row = master_df.iloc[i]

    x = np.load(
        get_cache_path(row)
    )

    shapes.add(
        x.shape
    )


print(
    "\nShapes found:",
    shapes
)


# Inspect one example
example = np.load(
    get_cache_path(
        master_df.iloc[0]
    )
)

print(
    "Example shape:",
    example.shape
)

print(
    "Mean:",
    round(
        float(example.mean()),
        4
    )
)

print(
    "Std:",
    round(
        float(example.std()),
        4
    )
)