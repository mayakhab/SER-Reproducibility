
# =====================================================
# SER MAJOR REVISION — THIRD DATASET: MELD
# STEP 1: DOWNLOAD ORIGINAL DATA
# =====================================================

# Historical notebook command: !pip -q install huggingface_hub hf_xet

import os
from pathlib import Path
# Historical Colab import omitted.
from huggingface_hub import hf_hub_download

MOUNT = "./workspace"

if not os.path.ismount(MOUNT):
    pass  # Historical Drive mount omitted.

BASE = Path("./workspace/revision")

DATASET_DIR = BASE / "third_dataset_MELD"
DATASET_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("MELD DATASET — DOWNLOAD")
print("=" * 60)

print("Saving to:", DATASET_DIR)

archive_path = hf_hub_download(
    repo_id="declare-lab/MELD",
    repo_type="dataset",
    filename="MELD.Raw.tar.gz",
    local_dir=str(DATASET_DIR)
)

archive_path = Path(archive_path)

print("\nDOWNLOAD COMPLETED")
print("Archive:", archive_path)
print(
    "File size (GB):",
    round(archive_path.stat().st_size / 1024**3, 2)
)

assert archive_path.stat().st_size > 5 * 1024**3, (
    "Downloaded file seems incomplete."
)

print("\nMELD DATASET DOWNLOADED SUCCESSFULLY")
