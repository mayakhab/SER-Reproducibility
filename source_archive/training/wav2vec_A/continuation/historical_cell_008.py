import os
import numpy as np
import pandas as pd
import librosa
from tqdm.auto import tqdm

# ============================================================
# WAV2VEC2 RAW WAVEFORM CACHE
# ============================================================

SAMPLE_RATE = 16000
DURATION_SEC = 4
MAX_SAMPLES = SAMPLE_RATE * DURATION_SEC   # 64000

MASTER_FILE = "./workspace/master_split_clean.csv"

WAVE_CACHE_PATH = "./workspace/wav2vec_waveforms.npy"
WAVE_INDEX_PATH = "./workspace/wav2vec_waveform_index.csv"

# ============================================================
# LOAD CLEAN MASTER DATA
# ============================================================

master_df = pd.read_csv(MASTER_FILE)

print("=" * 70)
print("WAV2VEC2 RAW CACHE CREATION")
print("=" * 70)

print("Total samples:", len(master_df))
print("Target sample rate:", SAMPLE_RATE)
print("Duration:", DURATION_SEC, "sec")
print("Samples per clip:", MAX_SAMPLES)

assert len(master_df) == 8498
assert master_df["sample_key"].duplicated().sum() == 0

# ============================================================
# CREATE MEMORY-MAPPED NPY FILE
# ============================================================

wave_cache = np.lib.format.open_memmap(
    WAVE_CACHE_PATH,
    mode="w+",
    dtype=np.float32,
    shape=(len(master_df), MAX_SAMPLES)
)

errors = []

# ============================================================
# LOAD -> RESAMPLE -> TRIM/PAD
# ============================================================

for i, row in tqdm(
    master_df.iterrows(),
    total=len(master_df),
    desc="Building Wav2Vec2 cache"
):

    try:

        audio, _ = librosa.load(
            row["path"],
            sr=SAMPLE_RATE,
            mono=True
        )

        # Trim from start if longer than 4 sec
        if len(audio) > MAX_SAMPLES:
            audio = audio[:MAX_SAMPLES]

        # Zero-pad if shorter than 4 sec
        elif len(audio) < MAX_SAMPLES:
            audio = np.pad(
                audio,
                (0, MAX_SAMPLES - len(audio)),
                mode="constant"
            )

        wave_cache[i] = audio.astype(np.float32)

    except Exception as e:

        errors.append({
            "index": i,
            "sample_key": row["sample_key"],
            "path": row["path"],
            "error": str(e)
        })

# ============================================================
# FLUSH TO DISK
# ============================================================

wave_cache.flush()
del wave_cache

# ============================================================
# CREATE INDEX FILE
# ============================================================

index_df = master_df[
    [
        "corpus",
        "filename",
        "sample_key",
        "emotion",
        "speaker"
    ]
].copy()

index_df["wave_index"] = np.arange(
    len(index_df)
)

index_df.to_csv(
    WAVE_INDEX_PATH,
    index=False
)

# ============================================================
# FINAL CHECKS
# ============================================================

check_cache = np.load(
    WAVE_CACHE_PATH,
    mmap_mode="r"
)

check_index = pd.read_csv(
    WAVE_INDEX_PATH
)

print("\n" + "=" * 70)
print("CACHE CHECK")
print("=" * 70)

print("Errors:", len(errors))
print("Wave cache shape:", check_cache.shape)
print("Wave cache dtype:", check_cache.dtype)
print("Index rows:", len(check_index))

print(
    "Duplicate sample keys:",
    check_index["sample_key"].duplicated().sum()
)

print(
    "Approx cache size:",
    round(
        os.path.getsize(WAVE_CACHE_PATH)
        / (1024 ** 3),
        2
    ),
    "GB"
)

if errors:
    print("\nFirst errors:")
    for x in errors[:10]:
        print(x)

# ============================================================
# HARD VALIDATION
# ============================================================

assert len(errors) == 0, (
    f"❌ Found {len(errors)} audio loading errors."
)

assert check_cache.shape == (
    8498,
    64000
)

assert check_cache.dtype == np.float32

assert len(check_index) == 8498

assert (
    check_index["sample_key"]
    .duplicated()
    .sum()
    == 0
)

print("\n✅ WAV2VEC2 RAW CACHE READY")
print("✅ Shape = (8498, 64000)")
print("✅ No loading errors")
print("✅ Index file saved")
print("\nNEXT: define Wav2Vec2 training pipeline")