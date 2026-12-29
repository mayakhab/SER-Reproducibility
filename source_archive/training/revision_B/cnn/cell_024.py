
# ==========================================================
# SER REVISION — R2-5
# CNN | Full training size = 5402 | Seed = 42
# Original architecture and training settings
# ==========================================================

import time
import json
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score, f1_score, balanced_accuracy_score
)

BASE = Path("./workspace/revision")
CACHE = BASE / "preprocessed"
INDEX_DIR = BASE / "training_indices"
OUT = BASE / "cnn_revision_results" / "seed42"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
MAX_EPOCHS = 20
PATIENCE = 5

LABELS = [
    "angry", "disgust", "fear",
    "happy", "neutral", "sad"
]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_all_seeds(SEED)

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.use_deterministic_algorithms(True, warn_only=True)

# ----------------------------------------------------------
# Load verified cache
# ----------------------------------------------------------

mel_bank = np.load(
    CACHE / "ser_logmel_64x251.npy",
    mmap_mode="r"
)

assert mel_bank.shape == (8498, 64, 251)

train_df = pd.read_csv(INDEX_DIR / "train_indices.csv")
val_df = pd.read_csv(INDEX_DIR / "validation_indices.csv")
test_df = pd.read_csv(INDEX_DIR / "test_indices.csv")

assert len(train_df) == 5402
assert len(val_df) == 1406
assert len(test_df) == 1690

class SERDataset(Dataset):
    def __init__(self, frame):
        self.indices = frame["cache_index"].to_numpy(dtype=np.int64)
        self.labels = frame["label_id"].to_numpy(dtype=np.int64)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        x = np.array(
            mel_bank[self.indices[i]],
            dtype=np.float32,
            copy=True
        )

        return (
            torch.from_numpy(x).unsqueeze(0),
            torch.tensor(self.labels[i], dtype=torch.long)
        )

generator = torch.Generator().manual_seed(SEED)

train_loader = DataLoader(
    SERDataset(train_df),
    batch_size=BATCH_SIZE,
    shuffle=True,
    generator=generator,
    num_workers=0
)

val_loader = DataLoader(
    SERDataset(val_df),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    SERDataset(test_df),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# ----------------------------------------------------------
# Original CNN architecture
# ----------------------------------------------------------

class CNN_SER(nn.Module):
    def __init__(self, num_classes=6):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))

model = CNN_SER().to(DEVICE)

params = sum(p.numel() for p in model.parameters())

print("Device:", DEVICE)
print("Parameters:", params)
print("Train:", len(train_df))
print("Validation:", len(val_df))
print("Test:", len(test_df))

assert params == 93894, "CNN architecture mismatch"

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# ----------------------------------------------------------
# Evaluation — logits retained for calibration
# ----------------------------------------------------------

@torch.no_grad()
def evaluate(model, loader):
    model.eval()

    logits_all = []
    labels_all = []

    for x, y in loader:
        x = x.to(DEVICE)

        logits = model(x)

        logits_all.append(logits.cpu().numpy())
        labels_all.append(y.numpy())

    logits = np.concatenate(logits_all)
    labels = np.concatenate(labels_all)

    predictions = logits.argmax(axis=1)

    metrics = {
        "accuracy": float(
            accuracy_score(labels, predictions)
        ),
        "macro_f1": float(
            f1_score(
                labels, predictions,
                average="macro",
                zero_division=0
            )
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(labels, predictions)
        )
    }

    return metrics, logits, labels

# ----------------------------------------------------------
# Training and early stopping
# ----------------------------------------------------------

checkpoint = OUT / "cnn_5402_seed42.pt"

best_val_f1 = -1.0
best_epoch = 0
patience_counter = 0
history = []

start = time.time()

for epoch in range(1, MAX_EPOCHS + 1):
    model.train()

    running_loss = 0.0

    for x, y in train_loader:
        x = x.to(DEVICE)
        y = y.to(DEVICE)

        optimizer.zero_grad()

        logits = model(x)
        loss = criterion(logits, y)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * x.size(0)

    train_loss = running_loss / len(train_df)

    val_metrics, _, _ = evaluate(model, val_loader)
    val_f1 = val_metrics["macro_f1"]

    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "val_macro_f1": val_f1
    })

    print(
        f"Epoch {epoch:02d} | "
        f"Loss: {train_loss:.4f} | "
        f"Val Macro-F1: {val_f1:.4f}",
        flush=True
    )

    if val_f1 > best_val_f1:
        best_val_f1 = val_f1
        best_epoch = epoch
        patience_counter = 0

        torch.save(model.state_dict(), checkpoint)
    else:
        patience_counter += 1

    if patience_counter >= PATIENCE:
        print("Early stopping triggered.")
        break

training_seconds = time.time() - start

# ----------------------------------------------------------
# Restore best validation checkpoint
# ----------------------------------------------------------

model.load_state_dict(
    torch.load(
        checkpoint,
        map_location=DEVICE,
        weights_only=True
    )
)

val_metrics, val_logits, val_labels = evaluate(
    model, val_loader
)

test_metrics, test_logits, test_labels = evaluate(
    model, test_loader
)

# Save outputs for R2-5
np.save(OUT / "validation_logits.npy", val_logits)
np.save(OUT / "validation_labels.npy", val_labels)

np.save(OUT / "test_logits.npy", test_logits)
np.save(OUT / "test_labels.npy", test_labels)

pd.DataFrame(history).to_csv(
    OUT / "training_history.csv",
    index=False
)

result = {
    "model": "CNN",
    "train_size": 5402,
    "seed": SEED,
    "best_epoch": best_epoch,
    "best_val_macro_f1": best_val_f1,
    "test_accuracy": test_metrics["accuracy"],
    "test_macro_f1": test_metrics["macro_f1"],
    "test_balanced_accuracy": test_metrics["balanced_accuracy"],
    "training_seconds": training_seconds,
    "parameters": params
}

(OUT / "result.json").write_text(
    json.dumps(result, indent=2)
)

assert val_logits.shape == (1406, 6)
assert test_logits.shape == (1690, 6)

print("\n" + "=" * 50)
print("CNN SEED 42 — TRAINING COMPLETED")
print("=" * 50)
print("Best epoch:", best_epoch)
print("Best Validation Macro-F1:", round(best_val_f1, 4))
print("Test Macro-F1:", round(test_metrics["macro_f1"], 4))
print("Test Accuracy:", round(test_metrics["accuracy"], 4))
print("Training seconds:", round(training_seconds, 1))
print("Saved to:", OUT)
print("CHECKPOINT AND LOGITS SAVED")
