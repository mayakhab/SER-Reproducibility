
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path("./workspace/revision")
CACHE = BASE / "preprocessed"
SPLITS = BASE / "splits"

index = pd.read_csv(CACHE / "ser_cache_index.csv")
master = pd.read_csv(SPLITS / "master_split_clean.csv")

mel = np.load(
    CACHE / "ser_logmel_64x251.npy",
    mmap_mode="r"
)
waves = np.load(
    CACHE / "ser_waveforms_64000.npy",
    mmap_mode="r"
)

assert mel.shape == (8498, 64, 251)
assert waves.shape == (8498, 64000)

assert len(index) == len(master) == 8498
assert index["cache_index"].tolist() == list(range(8498))
assert index["path"].is_unique
assert master["path"].is_unique

# Match samples by exact audio path, not row position
mapping = index[
    ["path", "cache_index", "emotion", "split"]
].copy()

mapping = mapping.rename(columns={
    "emotion": "cache_emotion",
    "split": "cache_split"
})

verified = master.merge(
    mapping,
    on="path",
    how="left",
    validate="one_to_one"
)

assert verified["cache_index"].notna().all()
assert (
    verified["emotion"] == verified["cache_emotion"]
).all()
assert (
    verified["split"] == verified["cache_split"]
).all()

LABELS = [
    "angry", "disgust", "fear",
    "happy", "neutral", "sad"
]

label_to_id = {
    name: i for i, name in enumerate(LABELS)
}

verified["label_id"] = verified["emotion"].map(label_to_id)

assert verified["label_id"].notna().all()

OUT = BASE / "training_indices"
OUT.mkdir(parents=True, exist_ok=True)

for split, expected in [
    ("train", 5402),
    ("validation", 1406),
    ("test", 1690)
]:
    subset = verified[
        verified["split"] == split
    ].copy()

    assert len(subset) == expected

    subset.to_csv(
        OUT / f"{split}_indices.csv",
        index=False
    )

    print(
        split.upper(),
        "| Samples:", len(subset),
        "| Cache indices:",
        subset["cache_index"].nunique()
    )

print("\nAll cache paths and labels match.")
print("Training indices saved:", OUT)
print("CACHE INDEX VERIFICATION PASSED")
