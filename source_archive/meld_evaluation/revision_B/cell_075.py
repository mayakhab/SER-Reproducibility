
# ============================================================
# SER MAJOR REVISION — R2-3
# MELD EXTERNAL TEST SET — LOG-MEL PREPROCESSING
# No model training
# ============================================================

import os
import json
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
ROOT = BASE / "third_dataset_MELD"

STATUS_FILE = ROOT / "meld_test_audio_status.csv"
CACHE_FILE = ROOT / "meld_test_logmel_64x251.npy"
LABELS_FILE = ROOT / "meld_test_labels.npy"
INDEX_FILE = ROOT / "meld_test_evaluation_index.csv"
AUDIT_FILE = ROOT / "meld_preprocessing_audit.json"

assert STATUS_FILE.exists()

df = pd.read_csv(STATUS_FILE)
df = df[df["split"] == "test"].reset_index(drop=True)

assert len(df) == 2329
assert df["audio_exists"].astype(str).str.lower().eq("true").all()
assert df["wav_path"].map(lambda x: Path(x).is_file()).all()
assert df["label_id"].between(0, 5).all()

# Exact processing configuration used in our reruns
SR = 16000
MAX_SAMPLES = 64000
N_MELS = 64
N_FFT = 1024
HOP_LENGTH = 256

print("=" * 60)
print("MELD LOG-MEL PREPROCESSING")
print("=" * 60)
print("Samples:", len(df))

# Resume-safe: do not overwrite a complete existing cache.
if CACHE_FILE.exists() and LABELS_FILE.exists() and INDEX_FILE.exists():
    old_cache = np.load(CACHE_FILE, mmap_mode="r")
    old_labels = np.load(LABELS_FILE)
    old_index = pd.read_csv(INDEX_FILE)

    if (
        old_cache.shape == (2329, 64, 251)
        and old_labels.shape == (2329,)
        and len(old_index) == 2329
        and np.array_equal(
            old_labels,
            df["label_id"].to_numpy(dtype=np.int64)
        )
        and old_index["clip_name"].tolist() == df["clip_name"].tolist()
    ):
        print("Existing complete cache found.")
        print("No preprocessing needed.")
        print("MELD PREPROCESSING COMPLETED")
        raise SystemExit

features = np.empty(
    (len(df), 64, 251),
    dtype=np.float32
)

duration_stats = []
failures = []

for i, row in df.iterrows():

    try:
        audio, sr = sf.read(
            row["wav_path"],
            dtype="float32",
            always_2d=False
        )

        assert sr == SR

        if audio.ndim == 2:
            audio = audio.mean(axis=1)

        if not np.isfinite(audio).all():
            raise ValueError("Non-finite audio values")

        original_duration = len(audio) / SR

        if len(audio) > MAX_SAMPLES:
            audio = audio[:MAX_SAMPLES]
        elif len(audio) < MAX_SAMPLES:
            audio = np.pad(
                audio,
                (0, MAX_SAMPLES - len(audio))
            )

        mel = librosa.feature.melspectrogram(
            y=audio,
            sr=SR,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            n_mels=N_MELS,
            fmin=0,
            power=2.0
        )

        mel_db = librosa.power_to_db(
            mel,
            ref=np.max
        )

        mel_normalized = (
            mel_db - mel_db.mean()
        ) / (mel_db.std() + 1e-6)

        assert mel_normalized.shape == (64, 251)
        assert np.isfinite(mel_normalized).all()

        features[i] = mel_normalized.astype(np.float32)

        duration_stats.append(original_duration)

    except Exception as exc:
        failures.append((i, row["clip_name"], str(exc)))

    if (i + 1) % 250 == 0:
        print(
            f"Processed {i+1}/{len(df)} | "
            f"Errors {len(failures)}",
            flush=True
        )

if failures:
    print("Preprocessing errors:")
    for item in failures[:15]:
        print(item)
    raise RuntimeError(
        f"{len(failures)} clips failed. "
        "No incomplete cache has been saved."
    )

labels = df["label_id"].to_numpy(dtype=np.int64)

assert features.shape == (2329, 64, 251)
assert np.isfinite(features).all()

# Save only after complete successful processing.
np.save(CACHE_FILE, features)
np.save(LABELS_FILE, labels)

df["evaluation_index"] = np.arange(len(df))
df.to_csv(INDEX_FILE, index=False)

audit = {
    "dataset": "MELD",
    "evaluation_split": "test",
    "excluded_emotion": "surprise",
    "n_samples": len(df),
    "sampling_rate": SR,
    "max_duration_seconds": 4,
    "n_mels": N_MELS,
    "n_fft": N_FFT,
    "hop_length": HOP_LENGTH,
    "fmin": 0,
    "power": 2.0,
    "normalization": "utterance-wise z-score",
    "features_shape": list(features.shape),
    "duration_mean_seconds": float(np.mean(duration_stats)),
    "duration_min_seconds": float(np.min(duration_stats)),
    "duration_max_seconds": float(np.max(duration_stats)),
    "audio_conversion": "ffmpeg mono 16kHz, maximum 4 seconds",
    "missing_or_failed_files": 0
}

with open(AUDIT_FILE, "w", encoding="utf-8") as f:
    json.dump(audit, f, indent=2)

print("\n" + "=" * 60)
print("MELD PREPROCESSING SUMMARY")
print("=" * 60)
print("Features shape:", features.shape)
print("Labels shape:", labels.shape)
print("Finite features:", np.isfinite(features).all())
print("Mean WAV duration:", round(np.mean(duration_stats), 3))
print("Min WAV duration:", round(np.min(duration_stats), 3))
print("Max WAV duration:", round(np.max(duration_stats), 3))
print("\nClass distribution:")
print(df["emotion"].value_counts().to_string())

print("\nFiles saved:")
print(CACHE_FILE)
print(LABELS_FILE)
print(INDEX_FILE)
print(AUDIT_FILE)

print("\nMELD PREPROCESSING COMPLETED")
