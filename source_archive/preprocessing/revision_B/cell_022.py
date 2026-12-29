
import numpy as np
import pandas as pd
import shutil
from pathlib import Path
from tqdm.auto import tqdm

BASE = Path("./workspace/revision")
CACHE = BASE / "preprocessed"
CACHE.mkdir(parents=True, exist_ok=True)

master = pd.read_csv(BASE / "splits/master_split_clean.csv")
assert len(master) == 8498

# Fixed sample order recorded in the index.
index = master.reset_index(drop=True).copy()
index.insert(0, "cache_index", np.arange(len(index)))

local = Path("./workspace/SER_CACHE_BUILD")
local.mkdir(parents=True, exist_ok=True)

mel_local = local / "ser_logmel_64x251.npy"
wave_local = local / "ser_waveforms_64000.npy"

# Do not silently overwrite existing verified caches.
outputs = [
    CACHE / mel_local.name,
    CACHE / wave_local.name,
    CACHE / "ser_cache_index.csv"
]

if any(p.exists() for p in outputs):
    raise FileExistsError(
        "Cache files already exist on Drive. "
        "Inspect them before running this cell again."
    )

mel_cache = np.lib.format.open_memmap(
    mel_local, mode="w+", dtype="float32",
    shape=(len(index), 64, 251)
)

wave_cache = np.lib.format.open_memmap(
    wave_local, mode="w+", dtype="float32",
    shape=(len(index), 64000)
)

try:
    for i, row in enumerate(
        tqdm(index.itertuples(index=False),
             total=len(index),
             desc="Preparing SER audio")
    ):
        path = row.path

        waveform = load_ser_waveform(path)
        logmel = extract_logmel(path)

        assert waveform.shape == (64000,)
        assert logmel.shape == (64, 251)
        assert np.isfinite(waveform).all()
        assert np.isfinite(logmel).all()

        wave_cache[i] = waveform
        mel_cache[i] = logmel

        if (i + 1) % 500 == 0:
            wave_cache.flush()
            mel_cache.flush()

finally:
    wave_cache.flush()
    mel_cache.flush()
    del wave_cache, mel_cache

# Save the index and cache files permanently
index.to_csv(CACHE / "ser_cache_index.csv", index=False)

shutil.copy2(mel_local, CACHE / mel_local.name)
shutil.copy2(wave_local, CACHE / wave_local.name)

# Verify the saved arrays
mel_check = np.load(
    CACHE / mel_local.name, mmap_mode="r"
)
wave_check = np.load(
    CACHE / wave_local.name, mmap_mode="r"
)

assert mel_check.shape == (8498, 64, 251)
assert wave_check.shape == (8498, 64000)
assert len(pd.read_csv(
    CACHE / "ser_cache_index.csv"
)) == 8498

print("\nSER AUDIO CACHE SAVED")
print("Log-Mel:", mel_check.shape)
print("Waveforms:", wave_check.shape)
print("Index rows:", len(index))
print("Drive:", CACHE)
