
# =====================================================
# SER REVISION — R2-5
# ORIGINAL-ARCHITECTURE CNN-LSTM | SEED 42
# 610,630 parameters | 5402 training samples
# =====================================================

import time, json, random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    f1_score, accuracy_score, balanced_accuracy_score
)

BASE = Path("./workspace/revision")
OUT = BASE / "cnnlstm_paper_architecture_results" / "seed42"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHECKPOINT = OUT / "cnnlstm_5402_seed42.pt"

if CHECKPOINT.exists() or (OUT / "result.json").exists():
    raise FileExistsError(
        "Seed 42 already exists. Refusing overwrite."
    )

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.use_deterministic_algorithms(True, warn_only=True)

# -------------------------------
# Verified dataset and splits
# -------------------------------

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
assert (len(train_df), len(val_df), len(test_df)) == (
    5402, 1406, 1690
)

class PaperCNNLSTMDataset(Dataset):
    def __init__(self, frame):
        self.indices = frame["cache_index"].to_numpy(
            dtype=np.int64
        )
        self.labels = frame["label_id"].to_numpy(
            dtype=np.int64
        )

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
    PaperCNNLSTMDataset(train_df),
    batch_size=32,
    shuffle=True,
    generator=generator,
    num_workers=0
)
val_loader = DataLoader(
    PaperCNNLSTMDataset(val_df),
    batch_size=32,
    shuffle=False,
    num_workers=0
)
test_loader = DataLoader(
    PaperCNNLSTMDataset(test_df),
    batch_size=32,
    shuffle=False,
    num_workers=0
)

# -------------------------------
# Recovered architecture: Cell 442
# -------------------------------

class VerifiedPaperCNNLSTM(nn.Module):
    def __init__(self):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d((2, 2))
        )

        self.lstm = nn.LSTM(
            input_size=64 * 16,
            hidden_size=128,
            num_layers=1,
            batch_first=True,
            bidirectional=False
        )

        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(128, 6)
        )

    def forward(self, x):
        # [B,1,64,251] -> [B,64,16,62]
        x = self.cnn(x)

        # [B,64,16,62] -> [B,62,64,16]
        x = x.permute(0, 3, 1, 2)

        # [B,62,64,16] -> [B,62,1024]
        x = x.flatten(start_dim=2)

        x, _ = self.lstm(x)

        # Temporal mean pooling
        x = x.mean(dim=1)

        return self.classifier(x)

model = VerifiedPaperCNNLSTM().to(DEVICE)
params = sum(p.numel() for p in model.parameters())
assert params == 610630

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()

@torch.no_grad()
def evaluate_paper_cnnlstm(model, loader):
    model.eval()
    logits_parts = []
    label_parts = []

    for x, y in loader:
        logits = model(x.to(DEVICE))
        logits_parts.append(logits.cpu().numpy())
        label_parts.append(y.numpy())

    logits = np.concatenate(logits_parts)
    labels = np.concatenate(label_parts)
    predictions = logits.argmax(axis=1)

    metrics = {
        "macro_f1": float(
            f1_score(
                labels, predictions,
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

print("Device:", DEVICE)
print("Model:", model.__class__.__name__)
print("Parameters:", params)
print(
    "Train:", len(train_df),
    "Val:", len(val_df),
    "Test:", len(test_df)
)

xb, _ = next(iter(val_loader))
with torch.no_grad():
    sample_out = model(xb[:2].to(DEVICE))
assert sample_out.shape == (2, 6)

print("Input shape:", xb.shape)
print("Output shape:", sample_out.shape)

# -------------------------------
# Training: max35, patience7
# -------------------------------

best_f1 = -1.0
best_epoch = 0
bad_epochs = 0
history = []

start = time.time()

for epoch in range(1, 36):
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
            model.parameters(), max_norm=5.0
        )

        optimizer.step()
        total_loss += loss.item() * len(y)

    val_metrics, _, _ = evaluate_paper_cnnlstm(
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
        torch.save(model.state_dict(), CHECKPOINT)
    else:
        bad_epochs += 1

    if bad_epochs >= 7:
        print("Early stopping triggered.")
        break

duration = time.time() - start

# -------------------------------
# Restore best and export logits
# -------------------------------

model.load_state_dict(
    torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=True
    )
)

val_metrics, val_logits, val_labels = evaluate_paper_cnnlstm(
    model, val_loader
)
test_metrics, test_logits, test_labels = evaluate_paper_cnnlstm(
    model, test_loader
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
    "model": "CNN-LSTM",
    "seed": SEED,
    "train_size": 5402,
    "parameters": params,
    "architecture": (
        "Conv32-64; flatten channels*frequency; "
        "1024-input, 128-hidden, 1-layer "
        "unidirectional LSTM; temporal mean pooling"
    ),
    "best_epoch": best_epoch,
    "best_val_macro_f1": best_f1,
    "test_macro_f1": test_metrics["macro_f1"],
    "test_accuracy": test_metrics["accuracy"],
    "test_balanced_accuracy":
        test_metrics["balanced_accuracy"],
    "training_seconds": duration,
    "protocol_status": (
        "retrained using recovered Cell 442 architecture"
    ),
    "preprocessing_note": (
        "Revision log-Mel cache; exact original "
        "preprocessing identity not verified."
    )
}

(OUT / "result.json").write_text(
    json.dumps(result, indent=2),
    encoding="utf-8"
)

print("\n" + "=" * 50)
print("VERIFIED PAPER CNN-LSTM — SEED 42 COMPLETED")
print("Best epoch:", best_epoch)
print("Validation Macro-F1:", round(best_f1, 4))
print("Test Macro-F1:", round(test_metrics["macro_f1"], 4))
print("Test Accuracy:", round(test_metrics["accuracy"], 4))
print("Training seconds:", round(duration, 1))
print("Saved:", OUT)
print("CHECKPOINT AND LOGITS SAVED")
