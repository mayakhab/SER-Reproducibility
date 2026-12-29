
import numpy as np
import pandas as pd
import librosa
from pathlib import Path

BASE = Path("./workspace/revision")
df = pd.read_csv(BASE / "splits/master_split_clean.csv")

cache = np.load(
    BASE / "preprocessed/ser_logmel_64x251.npy",
    mmap_mode="r"
)

def mel_explicit_old_settings(path):
    y = load_ser_waveform(path)

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=16000,
        n_fft=1024,
        hop_length=256,
        n_mels=64,
        fmin=20,
        fmax=8000
    )

    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_db = (
        mel_db - mel_db.mean()
    ) / (mel_db.std() + 1e-8)

    return mel_db.astype(np.float32)

sample_positions = [0, 500, 1500, 3000, 5000, 7000, 8497]
results = []

for i in sample_positions:
    row = df.iloc[i]

    # Current implementation with default Mel bounds
    current = extract_logmel(row["path"])

    # Implementation found in older notebook cells
    old = mel_explicit_old_settings(row["path"])

    stored = np.asarray(cache[i])

    results.append({
        "sample": row["filename"],
        "cache_vs_current_max": float(
            np.max(np.abs(stored - current))
        ),
        "current_vs_old_mean": float(
            np.mean(np.abs(current - old))
        ),
        "current_vs_old_max": float(
            np.max(np.abs(current - old))
        )
    })

report = pd.DataFrame(results)
print(report.to_string(index=False))

print(
    "\nMean preprocessing difference:",
    report["current_vs_old_mean"].mean()
)

assert (
    report["cache_vs_current_max"].max() < 1e-4
), "Cache does not match current preprocessing!"

print("\nPREPROCESSING COMPARISON COMPLETED")
