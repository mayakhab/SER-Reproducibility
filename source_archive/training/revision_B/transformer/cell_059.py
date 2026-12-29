
# ============================================================
# SER MAJOR REVISION — R2-5
# VERIFIED TRANSFORMER — CPU TRAINING
# SEEDS: 123, 2026
#
# Original architecture: Cell 444
# Parameters: 274,310
# Training samples: 5402
# Validation: 1406
# Test: 1690
# ============================================================

import os
import math
import time
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    f1_score,
    accuracy_score,
    balanced_accuracy_score
)

pass  # Historical Colab mount omitted.

# ============================================================
# 1. GOOGLE DRIVE
# ============================================================

MOUNT = "./workspace"

if not os.path.ismount(MOUNT):
    pass  # Historical Colab mount omitted.

BASE = Path(MOUNT) / "revision"

assert BASE.is_dir(), f"Project directory missing: {BASE}"

ROOT = BASE / "transformer_paper_architecture_results"
ROOT.mkdir(parents=True, exist_ok=True)

print("Google Drive connected")
print("Project folder:", BASE)

# ============================================================
# 2. CPU CONFIGURATION
# ============================================================

DEVICE = torch.device("cpu")

CPU_CORES = os.cpu_count() or 2
NUM_THREADS = min(4, CPU_CORES)

torch.set_num_threads(NUM_THREADS)

print("\nCPU CONFIGURATION")
print("Device:", DEVICE)
print("Logical CPU cores:", CPU_CORES)
print("PyTorch threads:", torch.get_num_threads())

# ============================================================
# 3. EXPERIMENT CONFIGURATION
# ============================================================

SEEDS = [123, 2026]

BATCH_SIZE = 32
MAX_EPOCHS = 35
PATIENCE = 7

LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 5.0

N_MELS = 64
D_MODEL = 128
NHEAD = 4
NUM_LAYERS = 2
DIM_FEEDFORWARD = 256
DROPOUT = 0.3
NUM_CLASSES = 6

# ============================================================
# 4. LOAD VERIFIED DATA
# ============================================================

CACHE_PATH = BASE / "preprocessed/ser_logmel_64x251.npy"

TRAIN_PATH = BASE / "training_indices/train_indices.csv"
VAL_PATH = BASE / "training_indices/validation_indices.csv"
TEST_PATH = BASE / "training_indices/test_indices.csv"

for path in [CACHE_PATH, TRAIN_PATH, VAL_PATH, TEST_PATH]:
    assert path.is_file(), f"Missing required file: {path}"

mel_bank = np.load(
    CACHE_PATH,
    mmap_mode="r"
)

train_df = pd.read_csv(TRAIN_PATH)
val_df = pd.read_csv(VAL_PATH)
test_df = pd.read_csv(TEST_PATH)

assert mel_bank.shape == (8498, 64, 251)
assert len(train_df) == 5402
assert len(val_df) == 1406
assert len(test_df) == 1690

print("\nDATA VERIFIED")
print("Mel cache:", mel_bank.shape)
print("Train:", len(train_df))
print("Validation:", len(val_df))
print("Test:", len(test_df))

# ============================================================
# 5. DATASET
# ============================================================

class TransformerSERDataset(Dataset):

    def __init__(self, frame):

        self.indices = frame[
            "cache_index"
        ].to_numpy(dtype=np.int64)

        self.labels = frame[
            "label_id"
        ].to_numpy(dtype=np.int64)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):

        x = np.array(
            mel_bank[self.indices[idx]],
            dtype=np.float32,
            copy=True
        )

        y = int(self.labels[idx])

        return (
            torch.from_numpy(x),
            torch.tensor(y, dtype=torch.long)
        )

# ============================================================
# 6. POSITIONAL ENCODING — ORIGINAL CELL 444
# ============================================================

class PaperPositionalEncoding(nn.Module):

    def __init__(self, d_model=128, max_len=1000):

        super().__init__()

        position = torch.arange(
            max_len
        ).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(0, d_model, 2)
            * (-math.log(10000.0) / d_model)
        )

        pe = torch.zeros(max_len, d_model)

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer(
            "pe",
            pe.unsqueeze(0)
        )

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

# ============================================================
# 7. VERIFIED TRANSFORMER MODEL — ORIGINAL CELL 444
# ============================================================

class VerifiedPaperTransformer(nn.Module):

    def __init__(self):

        super().__init__()

        self.input_projection = nn.Linear(
            N_MELS,
            D_MODEL
        )

        self.positional_encoding = PaperPositionalEncoding(
            d_model=D_MODEL,
            max_len=1000
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL,
            nhead=NHEAD,
            dim_feedforward=DIM_FEEDFORWARD,
            dropout=DROPOUT,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=NUM_LAYERS
        )

        self.norm = nn.LayerNorm(D_MODEL)

        self.classifier = nn.Sequential(
            nn.Dropout(DROPOUT),
            nn.Linear(D_MODEL, NUM_CLASSES)
        )

    def forward(self, x):

        # [B,64,251] -> [B,251,64]
        x = x.transpose(1, 2)

        x = self.input_projection(x)
        x = self.positional_encoding(x)
        x = self.transformer(x)
        x = self.norm(x)

        # Temporal mean pooling
        x = x.mean(dim=1)

        return self.classifier(x)

# ============================================================
# 8. EVALUATION
# ============================================================

@torch.no_grad()
def evaluate_transformer(model, loader):

    model.eval()

    logits_list = []
    labels_list = []

    for x, y in loader:

        logits = model(x.to(DEVICE))

        logits_list.append(
            logits.cpu().numpy()
        )

        labels_list.append(
            y.numpy()
        )

    logits = np.concatenate(logits_list, axis=0)
    labels = np.concatenate(labels_list, axis=0)

    predictions = logits.argmax(axis=1)

    metrics = {
        "macro_f1": float(
            f1_score(
                labels,
                predictions,
                average="macro",
                zero_division=0
            )
        ),

        "accuracy": float(
            accuracy_score(labels, predictions)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(labels, predictions)
        )
    }

    return metrics, logits, labels

# ============================================================
# 9. TRAIN ONE SEED
# ============================================================

def train_transformer_seed(seed):

    OUT = ROOT / f"seed{seed}"
    OUT.mkdir(parents=True, exist_ok=True)

    CHECKPOINT = OUT / f"transformer_5402_seed{seed}.pt"

    if CHECKPOINT.exists() or (OUT / "result.json").exists():
        print(
            f"\nSeed {seed}: existing experiment files found. "
            "Skipping to avoid overwriting."
        )
        return None

    print("\n" + "=" * 60)
    print(f"TRANSFORMER — SEED {seed} — CPU")
    print("=" * 60)

    # Reproducibility
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    torch.use_deterministic_algorithms(
        True,
        warn_only=True
    )

    generator = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        TransformerSERDataset(train_df),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        num_workers=0
    )

    val_loader = DataLoader(
        TransformerSERDataset(val_df),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        TransformerSERDataset(test_df),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    model = VerifiedPaperTransformer().to(DEVICE)

    parameters = sum(
        p.numel() for p in model.parameters()
    )

    assert parameters == 274310, (
        f"Parameter mismatch: {parameters}"
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    criterion = nn.CrossEntropyLoss()

    print("Device:", DEVICE)
    print("Parameters:", parameters)
    print("Seed:", seed)
    print("Training samples:", len(train_df))

    best_val_f1 = -1.0
    best_epoch = 0
    bad_epochs = 0

    history = []
    start_time = time.time()

    # ========================================================
    # 10. TRAINING LOOP
    # ========================================================

    for epoch in range(1, MAX_EPOCHS + 1):

        model.train()
        total_loss = 0.0

        for x, y in train_loader:

            x = x.to(DEVICE)
            y = y.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)

            logits = model(x)
            loss = criterion(logits, y)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=GRAD_CLIP
            )

            optimizer.step()

            total_loss += loss.item() * len(y)

        val_metrics, _, _ = evaluate_transformer(
            model,
            val_loader
        )

        val_f1 = val_metrics["macro_f1"]
        train_loss = total_loss / len(train_df)

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_macro_f1": val_f1
        })

        pd.DataFrame(history).to_csv(
            OUT / "training_history.csv",
            index=False
        )

        print(
            f"Seed {seed} | Epoch {epoch:02d} | "
            f"Loss {train_loss:.4f} | "
            f"Val Macro-F1 {val_f1:.4f}",
            flush=True
        )

        if val_f1 > best_val_f1:

            best_val_f1 = val_f1
            best_epoch = epoch
            bad_epochs = 0

            torch.save(
                model.state_dict(),
                CHECKPOINT
            )

        else:
            bad_epochs += 1

        if bad_epochs >= PATIENCE:
            print(f"Seed {seed}: Early stopping triggered.")
            break

    training_seconds = time.time() - start_time

    # ========================================================
    # 11. RESTORE BEST CHECKPOINT
    # ========================================================

    model.load_state_dict(
        torch.load(
            CHECKPOINT,
            map_location=DEVICE,
            weights_only=True
        )
    )

    val_metrics, val_logits, val_labels = (
        evaluate_transformer(
            model,
            val_loader
        )
    )

    test_metrics, test_logits, test_labels = (
        evaluate_transformer(
            model,
            test_loader
        )
    )

    # ========================================================
    # 12. VERIFY RESULTS
    # ========================================================

    assert val_logits.shape == (1406, 6)
    assert test_logits.shape == (1690, 6)

    assert np.isfinite(val_logits).all()
    assert np.isfinite(test_logits).all()

    assert np.array_equal(
        val_labels,
        val_df["label_id"].to_numpy()
    )

    assert np.array_equal(
        test_labels,
        test_df["label_id"].to_numpy()
    )

    # ========================================================
    # 13. SAVE LOGITS AND RESULTS
    # ========================================================

    np.save(
        OUT / "validation_logits.npy",
        val_logits
    )

    np.save(
        OUT / "validation_labels.npy",
        val_labels
    )

    np.save(
        OUT / "test_logits.npy",
        test_logits
    )

    np.save(
        OUT / "test_labels.npy",
        test_labels
    )

    result = {
        "model": "Transformer",
        "seed": seed,

        "train_size": len(train_df),
        "validation_size": len(val_df),
        "test_size": len(test_df),

        "parameters": parameters,

        "architecture": (
            "Original Cell 444: 64-to-128 projection, "
            "2 Transformer encoder layers, 4 attention "
            "heads, FFN 256, GELU, norm_first=True, "
            "final LayerNorm, temporal mean pooling"
        ),

        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "batch_size": BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "gradient_clip": GRAD_CLIP,

        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,

        "test_macro_f1": test_metrics["macro_f1"],
        "test_accuracy": test_metrics["accuracy"],
        "test_balanced_accuracy": (
            test_metrics["balanced_accuracy"]
        ),

        "training_seconds": training_seconds,
        "training_device": "cpu",
        "cpu_threads": NUM_THREADS,
        "torch_version": torch.__version__,

        "protocol_status": (
            "Reproduction using recovered Cell 444 architecture"
        ),

        "preprocessing_note": (
            "Revision Log-Mel cache used; exact original "
            "audio and preprocessing identity not "
            "independently established."
        )
    }

    with open(
        OUT / "result.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(result, file, indent=2)

    print("\n" + "=" * 60)
    print(f"TRANSFORMER SEED {seed} COMPLETED")
    print("=" * 60)

    print("Best epoch:", best_epoch)
    print("Validation Macro-F1:", round(best_val_f1, 4))
    print(
        "Test Macro-F1:",
        round(test_metrics["macro_f1"], 4)
    )
    print(
        "Test Accuracy:",
        round(test_metrics["accuracy"], 4)
    )
    print(
        "Training seconds:",
        round(training_seconds, 1)
    )
    print("Saved:", OUT)
    print("CHECKPOINT AND LOGITS SAVED")

    return result

# ============================================================
# 14. RUN REMAINING SEEDS
# ============================================================

for seed in SEEDS:
    train_transformer_seed(seed)

# ============================================================
# 15. SUMMARY — ALL THREE SEEDS
# ============================================================

result_paths = [
    ROOT / f"seed{seed}" / "result.json"
    for seed in [42, 123, 2026]
]

if all(path.is_file() for path in result_paths):

    results = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in result_paths
    ]

    scores = np.array([
        result["test_macro_f1"]
        for result in results
    ])

    print("\n" + "=" * 60)
    print("TRANSFORMER — ALL THREE SEEDS COMPLETED")
    print("=" * 60)

    print(
        "Test Macro-F1 per seed:",
        np.round(scores, 4)
    )

    print(
        "Mean ± SD:",
        f"{scores.mean():.4f} ± "
        f"{scores.std(ddof=1):.4f}"
    )

    print("Original paper: 0.5059 ± 0.0163")

else:
    print(
        "\nSome seeds are incomplete. "
        "Check the experiment folders before rerunning."
    )
