
# =========================================================
# SER REVISION — R2-5
# TRANSFORMER | RECOVERED CELL 444 | SEED 42
# Full train: 5402 | Validation: 1406 | Test: 1690
# =========================================================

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

BASE = Path("./workspace/revision")
OUT = BASE / "transformer_paper_architecture_results" / "seed42"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE = 32
MAX_EPOCHS = 35
PATIENCE = 7
LR = 3e-4
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 5.0

CHECKPOINT = OUT / "transformer_5402_seed42.pt"

if CHECKPOINT.exists() or (OUT / "result.json").exists():
    raise FileExistsError(
        "Seed 42 output already exists. Refusing overwrite."
    )

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.use_deterministic_algorithms(True, warn_only=True)

# =========================================================
# DATA
# =========================================================

mel_bank = np.load(
    BASE / "preprocessed/ser_logmel_64x251.npy",
    mmap_mode="r"
)

train_df = pd.read_csv(
    BASE / "training_indices/train_indices.csv"
)
val_df = pd.read_csv(
    BASE / "training_indices/validation_indices.csv"
)
test_df = pd.read_csv(
    BASE / "training_indices/test_indices.csv"
)

assert mel_bank.shape == (8498, 64, 251)
assert len(train_df) == 5402
assert len(val_df) == 1406
assert len(test_df) == 1690

class TransformerPaperDataset(Dataset):
    def __init__(self, frame):
        self.indices = frame["cache_index"].to_numpy(
            dtype=np.int64
        )
        self.labels = frame["label_id"].to_numpy(
            dtype=np.int64
        )

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        x = np.array(
            mel_bank[self.indices[idx]],
            dtype=np.float32,
            copy=True
        )

        return (
            torch.from_numpy(x),
            torch.tensor(
                self.labels[idx],
                dtype=torch.long
            )
        )

generator = torch.Generator().manual_seed(SEED)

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

# =========================================================
# ORIGINAL POSITIONAL ENCODING — CELL 444
# =========================================================

class PaperPositionalEncoding(nn.Module):
    def __init__(self, d_model=128, max_len=1000):
        super().__init__()

        position = torch.arange(max_len).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(0, d_model, 2)
            * (-math.log(10000.0) / d_model)
        )

        pe = torch.zeros(max_len, d_model)

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

# =========================================================
# ORIGINAL TRANSFORMER ARCHITECTURE — CELL 444
# =========================================================

class VerifiedPaperTransformer(nn.Module):
    def __init__(self):
        super().__init__()

        self.input_projection = nn.Linear(64, 128)

        self.positional_encoding = PaperPositionalEncoding(
            d_model=128,
            max_len=1000
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=128,
            nhead=4,
            dim_feedforward=256,
            dropout=0.3,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=2
        )

        self.norm = nn.LayerNorm(128)

        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(128, 6)
        )

    def forward(self, x):
        # [B,64,251] -> [B,251,64]
        x = x.transpose(1, 2)

        # [B,251,64] -> [B,251,128]
        x = self.input_projection(x)

        x = self.positional_encoding(x)
        x = self.transformer(x)
        x = self.norm(x)

        # Temporal mean pooling
        x = x.mean(dim=1)

        return self.classifier(x)

model = VerifiedPaperTransformer().to(DEVICE)

params = sum(p.numel() for p in model.parameters())
assert params == 274310, (
    f"Architecture mismatch: {params} parameters"
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR,
    weight_decay=WEIGHT_DECAY
)

criterion = nn.CrossEntropyLoss()

# =========================================================
# EVALUATION
# =========================================================

@torch.no_grad()
def evaluate_paper_transformer(model, loader):
    model.eval()

    logits_parts = []
    label_parts = []

    for x, y in loader:
        logits = model(x.to(DEVICE))

        logits_parts.append(logits.cpu().numpy())
        label_parts.append(y.numpy())

    logits = np.concatenate(logits_parts)
    labels = np.concatenate(label_parts)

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
            accuracy_score(labels, predicted)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(labels, predicted)
        )
    }

    return metrics, logits, labels

print("Device:", DEVICE)
print("Model:", model.__class__.__name__)
print("Parameters:", params)

print(
    "Train:", len(train_df),
    "Validation:", len(val_df),
    "Test:", len(test_df)
)

xb, _ = next(iter(val_loader))

with torch.no_grad():
    sample_out = model(xb[:2].to(DEVICE))

assert sample_out.shape == (2, 6)

print("Input shape:", xb.shape)
print("Output shape:", sample_out.shape)

# =========================================================
# TRAINING
# =========================================================

best_f1 = -1.0
best_epoch = 0
bad_epochs = 0
history = []

start = time.time()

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

    val_metrics, _, _ = evaluate_paper_transformer(
        model, val_loader
    )

    train_loss = total_loss / len(train_df)
    val_f1 = val_metrics["macro_f1"]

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

    if val_f1 > best_f1:
        best_f1 = val_f1
        best_epoch = epoch
        bad_epochs = 0

        torch.save(
            model.state_dict(),
            CHECKPOINT
        )
    else:
        bad_epochs += 1

    if bad_epochs >= PATIENCE:
        print("Early stopping triggered.")
        break

training_seconds = time.time() - start

# =========================================================
# RESTORE BEST CHECKPOINT AND SAVE LOGITS
# =========================================================

model.load_state_dict(
    torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=True
    )
)

val_metrics, val_logits, val_labels = (
    evaluate_paper_transformer(model, val_loader)
)

test_metrics, test_logits, test_labels = (
    evaluate_paper_transformer(model, test_loader)
)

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

np.save(OUT / "validation_logits.npy", val_logits)
np.save(OUT / "validation_labels.npy", val_labels)

np.save(OUT / "test_logits.npy", test_logits)
np.save(OUT / "test_labels.npy", test_labels)

result = {
    "model": "Transformer",
    "seed": SEED,
    "train_size": 5402,
    "parameters": params,
    "architecture": (
        "64-to-128 projection, sinusoidal positional encoding, "
        "2 encoder layers, 4 attention heads, FFN 256, "
        "GELU, norm_first=True, final LayerNorm, "
        "temporal mean pooling"
    ),
    "best_epoch": best_epoch,
    "best_val_macro_f1": best_f1,
    "test_macro_f1": test_metrics["macro_f1"],
    "test_accuracy": test_metrics["accuracy"],
    "test_balanced_accuracy": (
        test_metrics["balanced_accuracy"]
    ),
    "training_seconds": training_seconds,
    "optimizer": "AdamW",
    "learning_rate": LR,
    "weight_decay": WEIGHT_DECAY,
    "protocol_status": (
        "retrained using recovered Cell 444 architecture"
    ),
    "preprocessing_note": (
        "Revision log-Mel cache. Exact original "
        "audio/cache identity not independently verified."
    )
}

(OUT / "result.json").write_text(
    json.dumps(result, indent=2),
    encoding="utf-8"
)

print("\n" + "=" * 55)
print("VERIFIED PAPER TRANSFORMER — SEED 42 COMPLETED")
print("Parameters:", params)
print("Best epoch:", best_epoch)
print("Validation Macro-F1:", round(best_f1, 4))
print("Test Macro-F1:", round(test_metrics["macro_f1"], 4))
print("Test Accuracy:", round(test_metrics["accuracy"], 4))
print("Training seconds:", round(training_seconds, 1))
print("Saved:", OUT)
print("TRANSFORMER CHECKPOINT AND LOGITS SAVED")
