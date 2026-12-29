
# ============================================================
# SER MAJOR REVISION — R2-5
# VERIFIED ORIGINAL TRANSFORMER — SEED 42
#
# Recovered architecture: Original Notebook, Cell 444
# Published parameter count: 274,310
#
# Train: 5402 | Validation: 1406 | Test: 1690
# Google Drive: recovered mountpoint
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

# ============================================================
# 1. GOOGLE DRIVE
# ============================================================

pass  # Historical Colab mount omitted.

MOUNT = "./workspace"

if not os.path.ismount(MOUNT):
    pass  # Historical Colab mount omitted.

BASE = (
    Path(MOUNT) / "revision"
)

assert BASE.exists(), (
    f"Project folder not found: {BASE}"
)

OUT = (
    BASE
    / "transformer_paper_architecture_results"
    / "seed42"
)

OUT.mkdir(parents=True, exist_ok=True)

CHECKPOINT = OUT / "transformer_5402_seed42.pt"

if CHECKPOINT.exists() or (OUT / "result.json").exists():
    raise FileExistsError(
        "Transformer Seed 42 already exists. "
        "Refusing to overwrite the saved experiment."
    )

print("Google Drive:", MOUNT)
print("Project:", BASE)
print("Output:", OUT)

# ============================================================
# 2. EXPERIMENT CONFIGURATION
# ============================================================

SEED = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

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
# 3. REPRODUCIBILITY
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

torch.use_deterministic_algorithms(
    True,
    warn_only=True
)

# ============================================================
# 4. LOAD VERIFIED DATA
# ============================================================

CACHE_PATH = (
    BASE
    / "preprocessed"
    / "ser_logmel_64x251.npy"
)

TRAIN_PATH = (
    BASE
    / "training_indices"
    / "train_indices.csv"
)

VAL_PATH = (
    BASE
    / "training_indices"
    / "validation_indices.csv"
)

TEST_PATH = (
    BASE
    / "training_indices"
    / "test_indices.csv"
)

for path in [
    CACHE_PATH,
    TRAIN_PATH,
    VAL_PATH,
    TEST_PATH
]:
    assert path.is_file(), (
        f"Required file not found: {path}"
    )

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

assert set(train_df["label_id"].unique()).issubset(
    set(range(6))
)

print("\nDATA LOADED SUCCESSFULLY")
print("Mel cache:", mel_bank.shape)
print("Train:", len(train_df))
print("Validation:", len(val_df))
print("Test:", len(test_df))

# ============================================================
# 5. DATASET
# ============================================================

class TransformerPaperDataset(Dataset):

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

generator = torch.Generator()
generator.manual_seed(SEED)

train_loader = DataLoader(
    TransformerPaperDataset(train_df),
    batch_size=BATCH_SIZE,
    shuffle=True,
    generator=generator,
    num_workers=0
)

val_loader = DataLoader(
    TransformerPaperDataset(val_df),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    TransformerPaperDataset(test_df),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# ============================================================
# 6. ORIGINAL POSITIONAL ENCODING — CELL 444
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

        pe[:, 0::2] = torch.sin(
            position * div_term
        )

        pe[:, 1::2] = torch.cos(
            position * div_term
        )

        self.register_buffer(
            "pe",
            pe.unsqueeze(0)
        )

    def forward(self, x):

        return (
            x + self.pe[:, :x.size(1)]
        )

# ============================================================
# 7. VERIFIED ORIGINAL TRANSFORMER — CELL 444
# ============================================================

class VerifiedPaperTransformer(nn.Module):

    def __init__(self):

        super().__init__()

        self.input_projection = nn.Linear(
            N_MELS,
            D_MODEL
        )

        self.positional_encoding = (
            PaperPositionalEncoding(
                d_model=D_MODEL,
                max_len=1000
            )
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

        # Input: [B,64,251]
        # Sequence: [B,251,64]
        x = x.transpose(1, 2)

        x = self.input_projection(x)

        x = self.positional_encoding(x)

        x = self.transformer(x)

        x = self.norm(x)

        # Temporal mean pooling
        x = x.mean(dim=1)

        return self.classifier(x)

# ============================================================
# 8. BUILD MODEL AND VERIFY PARAMETER COUNT
# ============================================================

model = VerifiedPaperTransformer().to(DEVICE)

parameters = sum(
    p.numel()
    for p in model.parameters()
)

assert parameters == 274310, (
    f"Parameter mismatch: {parameters} != 274310"
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

criterion = nn.CrossEntropyLoss()

print("\n" + "=" * 55)
print("TRANSFORMER EXPERIMENT")
print("=" * 55)

print("Device:", DEVICE)
print("Model:", model.__class__.__name__)
print("Parameters:", parameters)
print("Seed:", SEED)
print("Train:", len(train_df))
print("Validation:", len(val_df))
print("Test:", len(test_df))

with torch.no_grad():

    xb, _ = next(iter(val_loader))

    # Two samples for architecture verification
    output = model(xb[:2].to(DEVICE))

    assert output.shape == (2, 6)

print("Input shape:", xb.shape)
print("Output shape:", output.shape)
print("MODEL ARCHITECTURE VERIFIED")

# ============================================================
# 9. EVALUATION
# ============================================================

@torch.no_grad()
def evaluate_transformer(model, loader):

    model.eval()

    logits_parts = []
    labels_parts = []

    for x, y in loader:

        x = x.to(DEVICE)

        logits = model(x)

        logits_parts.append(
            logits.cpu().numpy()
        )

        labels_parts.append(
            y.numpy()
        )

    logits = np.concatenate(
        logits_parts,
        axis=0
    )

    labels = np.concatenate(
        labels_parts,
        axis=0
    )

    predicted = logits.argmax(axis=1)

    metrics = {
        "macro_f1": float(
            f1_score(
                labels,
                predicted,
                average="macro",
                zero_division=0
            )
        ),

        "accuracy": float(
            accuracy_score(
                labels,
                predicted
            )
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(
                labels,
                predicted
            )
        )
    }

    return metrics, logits, labels

# ============================================================
# 10. TRAINING
# ============================================================

best_val_f1 = -1.0
best_epoch = 0
patience_counter = 0

history = []

start_time = time.time()

for epoch in range(1, MAX_EPOCHS + 1):

    model.train()

    total_loss = 0.0

    for x, y in train_loader:

        x = x.to(DEVICE)
        y = y.to(DEVICE)

        optimizer.zero_grad(
            set_to_none=True
        )

        logits = model(x)

        loss = criterion(
            logits,
            y
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=GRAD_CLIP
        )

        optimizer.step()

        total_loss += (
            loss.item() * len(y)
        )

    # Validation Macro-F1
    val_metrics, _, _ = evaluate_transformer(
        model,
        val_loader
    )

    val_f1 = val_metrics["macro_f1"]

    train_loss = (
        total_loss / len(train_df)
    )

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
        f"Epoch {epoch:02d} | "
        f"Loss {train_loss:.4f} | "
        f"Val Macro-F1 {val_f1:.4f}",
        flush=True
    )

    if val_f1 > best_val_f1:

        best_val_f1 = val_f1
        best_epoch = epoch
        patience_counter = 0

        torch.save(
            model.state_dict(),
            CHECKPOINT
        )

    else:

        patience_counter += 1

    if patience_counter >= PATIENCE:

        print("Early stopping triggered.")
        break

training_seconds = (
    time.time() - start_time
)

# ============================================================
# 11. RESTORE BEST VALIDATION CHECKPOINT
# ============================================================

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

# ============================================================
# 12. VERIFY LOGITS AND LABEL ALIGNMENT
# ============================================================

assert val_logits.shape == (1406, 6)
assert test_logits.shape == (1690, 6)

assert np.isfinite(
    val_logits
).all()

assert np.isfinite(
    test_logits
).all()

assert np.array_equal(
    val_labels,
    val_df["label_id"].to_numpy()
)

assert np.array_equal(
    test_labels,
    test_df["label_id"].to_numpy()
)

# ============================================================
# 13. SAVE VALIDATION AND TEST LOGITS
# ============================================================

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

# ============================================================
# 14. SAVE RESULT AND EXPERIMENT PROVENANCE
# ============================================================

result = {
    "model": "Transformer",

    "seed": SEED,
    "train_size": len(train_df),
    "validation_size": len(val_df),
    "test_size": len(test_df),

    "parameters": parameters,

    "architecture": {
        "input_features": N_MELS,
        "d_model": D_MODEL,
        "attention_heads": NHEAD,
        "encoder_layers": NUM_LAYERS,
        "dim_feedforward": DIM_FEEDFORWARD,
        "dropout": DROPOUT,
        "activation": "gelu",
        "norm_first": True,
        "final_layer_norm": True,
        "temporal_mean_pooling": True
    },

    "training": {
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "batch_size": BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "gradient_clip": GRAD_CLIP
    },

    "best_epoch": best_epoch,

    "best_val_macro_f1": best_val_f1,

    "test_macro_f1": (
        test_metrics["macro_f1"]
    ),

    "test_accuracy": (
        test_metrics["accuracy"]
    ),

    "test_balanced_accuracy": (
        test_metrics["balanced_accuracy"]
    ),

    "training_seconds": training_seconds,

    "device": str(DEVICE),
    "torch_version": torch.__version__,

    "protocol_status": (
        "Reproduction using recovered Cell 444 architecture"
    ),

    "preprocessing_note": (
        "Revision Log-Mel cache used. "
        "Exact original audio and preprocessing identity "
        "not independently established."
    )
}

with open(
    OUT / "result.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(
        result,
        file,
        indent=2
    )

# ============================================================
# 15. FINAL RESULTS
# ============================================================

print("\n" + "=" * 60)
print("VERIFIED PAPER TRANSFORMER — SEED 42 COMPLETED")
print("=" * 60)

print("Parameters:", parameters)
print("Best epoch:", best_epoch)

print(
    "Validation Macro-F1:",
    round(best_val_f1, 4)
)

print(
    "Test Macro-F1:",
    round(
        test_metrics["macro_f1"],
        4
    )
)

print(
    "Test Accuracy:",
    round(
        test_metrics["accuracy"],
        4
    )
)

print(
    "Training seconds:",
    round(
        training_seconds,
        1
    )
)

print("Saved:", OUT)

print(
    "TRANSFORMER CHECKPOINT AND LOGITS SAVED"
)
