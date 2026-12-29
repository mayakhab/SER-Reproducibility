
# ===================================================
# SER MAJOR REVISION — R2-6
# CPU LATENCY PREPARATION + CHECKPOINT AUDIT
# No training — no files overwritten
# ===================================================

import os
import json
import platform
from pathlib import Path

import torch
import numpy as np
import pandas as pd

pass  # Historical Colab mount omitted.

MOUNT = "./workspace"

if not os.path.ismount(MOUNT):
    pass  # Historical Colab mount omitted.

BASE = Path(MOUNT) / "revision"

assert BASE.is_dir(), "Project folder not found."

# ---------------------------------------
# 1. CPU INFORMATION
# ---------------------------------------

DEVICE = torch.device("cpu")

logical_cores = os.cpu_count() or 1
torch.set_num_threads(min(4, logical_cores))

print("=" * 65)
print("R2-6 — CPU ENVIRONMENT")
print("=" * 65)

print("Device:", DEVICE)
print("Processor:", platform.processor() or "Not reported")
print("Platform:", platform.platform())
print("Logical CPU cores:", logical_cores)

try:
    import psutil
    print("Physical CPU cores:", psutil.cpu_count(logical=False))
except ImportError:
    print("Physical CPU cores: Not available")

print("Torch threads:", torch.get_num_threads())
print("PyTorch version:", torch.__version__)
print("NumPy version:", np.__version__)

try:
    import librosa
    print("Librosa version:", librosa.__version__)
except ImportError:
    print("Librosa: Not installed")

# ---------------------------------------
# 2. CHECKPOINT DISCOVERY
# ---------------------------------------

models = {
    "CNN": BASE / "cnn_revision_results",
    "LSTM": BASE / "lstm_paper_architecture_results",
    "CNN-LSTM": BASE / "cnnlstm_paper_architecture_results",
    "Transformer": BASE / "transformer_paper_architecture_results"
}

extensions = {".pt", ".pth", ".ckpt", ".safetensors"}

print("\n" + "=" * 65)
print("CHECKPOINT AUDIT")
print("=" * 65)

for model_name, root in models.items():

    print(f"\nMODEL: {model_name}")
    print("Folder:", root)

    if not root.is_dir():
        print("MISSING MODEL FOLDER")
        continue

    for seed in [42, 123, 2026]:

        seed_dir = root / f"seed{seed}"

        if not seed_dir.is_dir():
            print(f"Seed {seed}: MISSING DIRECTORY")
            continue

        checkpoints = [
            p for p in seed_dir.iterdir()
            if p.is_file() and p.suffix.lower() in extensions
        ]

        if not checkpoints:
            print(f"Seed {seed}: NO CHECKPOINT")
            continue

        for checkpoint in checkpoints:
            size_mb = checkpoint.stat().st_size / (1024 ** 2)

            print(
                f"Seed {seed}: {checkpoint.name} "
                f"({size_mb:.2f} MB)"
            )

            try:
                state = torch.load(
                    checkpoint,
                    map_location="cpu",
                    weights_only=True
                )

                if isinstance(state, dict):
                    if "model_state_dict" in state:
                        state = state["model_state_dict"]

                    print(
                        "  Stored parameter tensors:",
                        len(state)
                    )
                    print(
                        "  First layer names:",
                        list(state.keys())[:5]
                    )

            except Exception as exc:
                print(
                    "  Checkpoint inspection:",
                    type(exc).__name__,
                    str(exc)[:180]
                )

# ---------------------------------------
# 3. AUDIO INPUT CHECK
# ---------------------------------------

print("\n" + "=" * 65)
print("AUDIO INPUT AUDIT")
print("=" * 65)

test_path = BASE / "training_indices/test_indices.csv"
wave_path = BASE / "preprocessed/ser_waveforms_64000.npy"
mel_path = BASE / "preprocessed/ser_logmel_64x251.npy"

for label, path in [
    ("Test indices", test_path),
    ("Waveform cache", wave_path),
    ("Log-Mel cache", mel_path)
]:
    print(
        label + ":",
        "FOUND" if path.is_file() else "MISSING"
    )

if test_path.is_file():
    test_df = pd.read_csv(test_path)
    print("Test samples:", len(test_df))
    print("Columns:", list(test_df.columns))

    if "path" in test_df.columns:
        print(
            "First audio path:",
            test_df["path"].iloc[0]
        )
        print(
            "First audio file accessible:",
            Path(str(test_df["path"].iloc[0])).is_file()
        )

print("\nR2-6 PREPARATION AUDIT COMPLETED")
