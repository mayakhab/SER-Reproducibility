
import os
import numpy as np
import pandas as pd
import librosa
import soundfile as sf
from pathlib import Path
pass  # Historical Colab mount omitted.

MOUNT = "./workspace"
if not os.path.ismount(MOUNT):
    pass  # Historical Colab mount omitted.

BASE = Path(MOUNT) / "revision"

cache = np.load(
    BASE / "preprocessed/ser_logmel_64x251.npy",
    mmap_mode="r"
)
index = pd.read_csv(
    BASE / "preprocessed/ser_cache_index.csv"
)

print("Cache shape:", cache.shape)
print("Index columns:", index.columns.tolist())
print("Index rows:", len(index))

assert len(index) == len(cache)

# Inspect path fields before selecting audio files.
path_candidates = [
    c for c in index.columns
    if "path" in c.lower()
]

assert path_candidates, "No audio path column found"

path_column = path_candidates[0]
print("Selected path column:", path_column)

rng = np.random.default_rng(42)
sample_indices = rng.choice(
    len(index),
    size=min(20, len(index)),
    replace=False
)

def preprocess_audio(path):
    audio, sr = sf.read(
        str(path),
        dtype="float32",
        always_2d=False
    )

    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    if sr != 16000:
        audio = librosa.resample(
            audio,
            orig_sr=sr,
            target_sr=16000
        )

    audio = audio[:64000]

    if len(audio) < 64000:
        audio = np.pad(
            audio,
            (0, 64000 - len(audio))
        )

    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=16000,
        n_fft=1024,
        hop_length=256,
        n_mels=64,
        fmin=0,
        power=2.0
    )

    mel_db = librosa.power_to_db(
        mel,
        ref=np.max
    )

    return (
        (mel_db - mel_db.mean()) /
        (mel_db.std() + 1e-6)
    ).astype(np.float32)

rows = []

for i in sample_indices:

    original_path = str(index.iloc[i][path_column])

    # Fix previous Colab mount prefix.
    actual_path = original_path.replace(
        "./workspace/",
        f"{MOUNT}/"
    )

    if not Path(actual_path).is_file():
        print("Missing:", actual_path)
        continue

    reconstructed = preprocess_audio(actual_path)
    saved = np.asarray(cache[i], dtype=np.float32)

    difference = np.abs(reconstructed - saved)

    rows.append({
        "Index": int(i),
        "Mean_Absolute_Difference": float(difference.mean()),
        "Max_Absolute_Difference": float(difference.max())
    })

results = pd.DataFrame(rows)

print("\n" + "=" * 65)
print("PREPROCESSING REPRODUCIBILITY AUDIT")
print("=" * 65)

if len(results):
    print(results.round(8).to_string(index=False))
    print("\nMaximum difference:",
          results["Max_Absolute_Difference"].max())
else:
    print("No audio files were located.")

output = (
    BASE / "third_dataset_MELD" /
    "cross_dataset_evaluation" /
    "original_preprocessing_reproducibility.csv"
)
results.to_csv(output, index=False)

print("\nPREPROCESSING REPRODUCIBILITY AUDIT COMPLETED")
