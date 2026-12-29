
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
ROOT = BASE / "third_dataset_MELD"
OUT = ROOT / "cross_dataset_evaluation"

source = np.load(
    BASE / "preprocessed/ser_logmel_64x251.npy",
    mmap_mode="r"
)
meld = np.load(
    ROOT / "meld_test_logmel_64x251.npy",
    mmap_mode="r"
)
manifest = pd.read_csv(
    ROOT / "meld_test_evaluation_index.csv"
)

assert source.shape == (8498, 64, 251)
assert meld.shape == (2329, 64, 251)

rng = np.random.default_rng(42)

source_idx = rng.choice(len(source), 1000, replace=False)
meld_idx = rng.choice(len(meld), 1000, replace=False)

def feature_audit(data, indices):
    x = np.asarray(data[indices], dtype=np.float32)

    # Because global utterance z-normalization is used,
    # compare spectral/temporal structure, not just global mean/std.
    per_mel_mean = x.mean(axis=2)
    per_mel_std = x.std(axis=2)

    return {
        "global_mean": float(x.mean()),
        "global_std": float(x.std()),
        "mean_abs_value": float(np.abs(x).mean()),
        "fraction_below_minus_2": float((x < -2).mean()),
        "fraction_above_plus_2": float((x > 2).mean()),
        "mean_temporal_variation": float(per_mel_std.mean()),
        "mean_frequency_variation": float(
            per_mel_mean.std(axis=1).mean()
        ),
        "nonfinite": int((~np.isfinite(x)).sum())
    }

original_stats = feature_audit(source, source_idx)
meld_stats = feature_audit(meld, meld_idx)

comparison = pd.DataFrame({
    "Original_CREMA_RAVDESS": original_stats,
    "MELD": meld_stats
})

print("=" * 60)
print("FEATURE DISTRIBUTION COMPARISON")
print("=" * 60)
print(comparison.round(5).to_string())

# Inspect duration and padding-related effects from real WAV files.
import soundfile as sf

durations = []
rms_values = []
peak_values = []

for p in manifest["wav_path"]:
    audio, sr = sf.read(p, dtype="float32")
    assert sr == 16000
    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    durations.append(len(audio) / sr)
    rms_values.append(float(np.sqrt(np.mean(audio ** 2))))
    peak_values.append(float(np.max(np.abs(audio))))

durations = np.array(durations)
rms_values = np.array(rms_values)
peak_values = np.array(peak_values)

print("\n" + "=" * 60)
print("MELD AUDIO DIAGNOSTICS")
print("=" * 60)
print("Duration < 1 second:", int((durations < 1).sum()))
print("Duration < 2 seconds:", int((durations < 2).sum()))
print("Duration < 3 seconds:", int((durations < 3).sum()))
print("Duration >= 3 seconds:", int((durations >= 3).sum()))
print("Median duration:", round(float(np.median(durations)), 3))
print("Median RMS:", round(float(np.median(rms_values)), 6))
print("Near-silent clips (RMS < 0.001):",
      int((rms_values < 0.001).sum()))
print("Nonfinite RMS:", int((~np.isfinite(rms_values)).sum()))

# Verify current class ID mapping against original Emotion labels.
expected_mapping = {
    "anger": 0,
    "disgust": 1,
    "fear": 2,
    "joy": 3,
    "neutral": 4,
    "sadness": 5
}

mapping_ok = manifest.apply(
    lambda r: expected_mapping.get(
        str(r["emotion_original"]).strip().lower(), -1
    ) == int(r["label_id"]),
    axis=1
)

print("\nLABEL MAPPING")
print("Correct:", int(mapping_ok.sum()), "/", len(mapping_ok))
print("Incorrect:", int((~mapping_ok).sum()))

assert mapping_ok.all(), "Label mapping mismatch!"

comparison.to_csv(
    OUT / "meld_vs_original_feature_audit.csv"
)

pd.DataFrame({
    "clip_name": manifest["clip_name"],
    "emotion": manifest["emotion"],
    "duration_sec": durations,
    "rms": rms_values,
    "peak": peak_values
}).to_csv(
    OUT / "meld_audio_quality_audit.csv",
    index=False
)

print("\nMELD FEATURE AND AUDIO AUDIT COMPLETED")
