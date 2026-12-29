
# ==========================================================
# SER R2-5 — VERIFIED TRANSFORMER
# Train remaining seeds: 123, 2026
# Original architecture from Cell 444
# ==========================================================

import os, math, time, json, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score, accuracy_score, balanced_accuracy_score
pass  # Historical Colab mount omitted.

MOUNT = "./workspace"
if not os.path.ismount(MOUNT):
    pass  # Historical Colab mount omitted.

BASE = Path(MOUNT) / "revision"
ROOT = BASE / "transformer_paper_architecture_results"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

assert DEVICE.type == "cuda", "Select a GPU runtime in Colab."

MEL = np.load(
    BASE / "preprocessed/ser_logmel_64x251.npy",
    mmap_mode="r"
)
train_df = pd.read_csv(BASE / "training_indices/train_indices.csv")
val_df = pd.read_csv(BASE / "training_indices/validation_indices.csv")
test_df = pd.read_csv(BASE / "training_indices/test_indices.csv")

assert MEL.shape == (8498, 64, 251)
assert (len(train_df), len(val_df), len(test_df)) == (5402, 1406, 1690)

class SERDataset(Dataset):
    def __init__(self, df):
        self.idx = df["cache_index"].to_numpy(dtype=np.int64)
        self.y = df["label_id"].to_numpy(dtype=np.int64)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        x = np.array(MEL[self.idx[i]], dtype=np.float32, copy=True)
        return torch.from_numpy(x), torch.tensor(int(self.y[i]))

class PositionalEncoding(nn.Module):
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

class PaperTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_projection = nn.Linear(64, 128)
        self.positional_encoding = PositionalEncoding(128, 1000)
        layer = nn.TransformerEncoderLayer(
            d_model=128,
            nhead=4,
            dim_feedforward=256,
            dropout=0.3,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=2)
        self.norm = nn.LayerNorm(128)
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(128, 6)
        )

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.input_projection(x)
        x = self.positional_encoding(x)
        x = self.transformer(x)
        x = self.norm(x)
        return self.classifier(x.mean(dim=1))

@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    logits_all, labels_all = [], []
    for x, y in loader:
        logits_all.append(model(x.to(DEVICE)).cpu().numpy())
        labels_all.append(y.numpy())

    logits = np.concatenate(logits_all)
    labels = np.concatenate(labels_all)
    pred = logits.argmax(axis=1)

    metrics = {
        "macro_f1": float(f1_score(
            labels, pred, average="macro", zero_division=0
        )),
        "accuracy": float(accuracy_score(labels, pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(labels, pred)
        )
    }
    return metrics, logits, labels

def train_seed(seed):
    out = ROOT / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / f"transformer_5402_seed{seed}.pt"

    if checkpoint.exists() or (out / "result.json").exists():
        print(f"\nSeed {seed}: existing files found; skipping to avoid overwrite.")
        return

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

    generator = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        SERDataset(train_df), batch_size=32,
        shuffle=True, generator=generator, num_workers=0
    )
    val_loader = DataLoader(
        SERDataset(val_df), batch_size=32, shuffle=False, num_workers=0
    )
    test_loader = DataLoader(
        SERDataset(test_df), batch_size=32, shuffle=False, num_workers=0
    )

    model = PaperTransformer().to(DEVICE)
    params = sum(p.numel() for p in model.parameters())
    assert params == 274310

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=3e-4, weight_decay=1e-4
    )
    criterion = nn.CrossEntropyLoss()

    best_f1 = -1.0
    best_epoch = 0
    bad_epochs = 0
    history = []
    start = time.time()

    for epoch in range(1, 36):
        model.train()
        total_loss = 0.0

        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=5.0
            )
            optimizer.step()
            total_loss += loss.item() * len(y)

        vm, _, _ = evaluate(model, val_loader)
        val_f1 = vm["macro_f1"]
        avg_loss = total_loss / len(train_df)

        history.append({
            "epoch": epoch,
            "train_loss": avg_loss,
            "val_macro_f1": val_f1
        })
        pd.DataFrame(history).to_csv(
            out / "training_history.csv", index=False
        )

        print(
            f"Seed {seed} | Epoch {epoch:02d} | "
            f"Loss {avg_loss:.4f} | Val Macro-F1 {val_f1:.4f}",
            flush=True
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch
            bad_epochs = 0
            torch.save(model.state_dict(), checkpoint)
        else:
            bad_epochs += 1

        if bad_epochs >= 7:
            print(f"Seed {seed}: Early stopping.")
            break

    duration = time.time() - start
    model.load_state_dict(
        torch.load(checkpoint, map_location=DEVICE, weights_only=True)
    )

    _, vl, vy = evaluate(model, val_loader)
    tm, tl, ty = evaluate(model, test_loader)

    assert vl.shape == (1406, 6)
    assert tl.shape == (1690, 6)
    assert np.isfinite(vl).all() and np.isfinite(tl).all()
    assert np.array_equal(vy, val_df["label_id"].to_numpy())
    assert np.array_equal(ty, test_df["label_id"].to_numpy())

    np.save(out / "validation_logits.npy", vl)
    np.save(out / "validation_labels.npy", vy)
    np.save(out / "test_logits.npy", tl)
    np.save(out / "test_labels.npy", ty)

    result = {
        "model": "Transformer",
        "seed": seed,
        "train_size": 5402,
        "parameters": params,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_f1,
        "test_macro_f1": tm["macro_f1"],
        "test_accuracy": tm["accuracy"],
        "test_balanced_accuracy": tm["balanced_accuracy"],
        "training_seconds": duration,
        "architecture": "Recovered Cell 444",
        "optimizer": "AdamW",
        "learning_rate": 3e-4,
        "weight_decay": 1e-4,
        "preprocessing_note": (
            "Revision Log-Mel cache; exact original audio/cache "
            "identity has not been independently established."
        )
    }
    (out / "result.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )

    print(f"\nTRANSFORMER SEED {seed} COMPLETED")
    print("Best epoch:", best_epoch)
    print("Test Macro-F1:", round(tm["macro_f1"], 4))
    print("Test Accuracy:", round(tm["accuracy"], 4))
    print("Training seconds:", round(duration, 1))
    print("CHECKPOINT AND LOGITS SAVED\n")

print("Device:", DEVICE)
print("Original architecture parameters: 274310")

for seed in [123, 2026]:
    train_seed(seed)

# Summary only when all three final results exist
result_paths = [
    ROOT / f"seed{seed}" / "result.json"
    for seed in [42, 123, 2026]
]

if all(p.is_file() for p in result_paths):
    results = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in result_paths
    ]
    scores = np.array([r["test_macro_f1"] for r in results])

    print("=" * 55)
    print("TRANSFORMER — ALL THREE SEEDS COMPLETED")
    print("Macro-F1 per seed:", np.round(scores, 4))
    print(
        "Mean ± SD:",
        f"{scores.mean():.4f} ± {scores.std(ddof=1):.4f}"
    )
    print("Original paper: 0.5059 ± 0.0163")
else:
    print("Some seed results are incomplete; see output folders.")
