
# ==========================================================
# SER REVISION — R2-5
# CNN full-data training: seeds 123 and 2026
# Reuses CNN_SER, SERDataset, evaluate from seed 42
# ==========================================================

import time
import json
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import DataLoader

BASE = Path("./workspace/revision")
INDEX_DIR = BASE / "training_indices"
RESULTS = BASE / "cnn_revision_results"

# Must use the same model and helper functions as Seed 42
assert "CNN_SER" in globals()
assert "SERDataset" in globals()
assert "evaluate" in globals()
assert "mel_bank" in globals()

train_df = pd.read_csv(INDEX_DIR / "train_indices.csv")
val_df = pd.read_csv(INDEX_DIR / "validation_indices.csv")
test_df = pd.read_csv(INDEX_DIR / "test_indices.csv")

assert len(train_df) == 5402
assert len(val_df) == 1406
assert len(test_df) == 1690

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = 32
LEARNING_RATE = 1e-3
MAX_EPOCHS = 20
PATIENCE = 5

def set_seed_for_run(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(
        True, warn_only=True
    )

def train_cnn_seed(seed):
    out = RESULTS / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)

    checkpoint = out / f"cnn_5402_seed{seed}.pt"
    result_path = out / "result.json"

    # Never silently overwrite completed experiments
    if checkpoint.exists() or result_path.exists():
        raise FileExistsError(
            f"Existing result for seed {seed}: {out}"
        )

    set_seed_for_run(seed)

    # Fresh model for every seed
    model = CNN_SER().to(DEVICE)

    params = sum(
        p.numel() for p in model.parameters()
    )
    assert params == 93894

    generator = torch.Generator().manual_seed(seed)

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

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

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

            running_loss += (
                loss.item() * x.size(0)
            )

        train_loss = running_loss / len(train_df)

        val_metrics, _, _ = evaluate(
            model, val_loader
        )
        val_f1 = val_metrics["macro_f1"]

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_macro_f1": val_f1
        })

        print(
            f"Seed {seed} | Epoch {epoch:02d} | "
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
                checkpoint
            )
        else:
            patience_counter += 1

        if patience_counter >= PATIENCE:
            print(
                f"Seed {seed}: Early stopping"
            )
            break

    training_seconds = time.time() - start

    # Restore best validation checkpoint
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

    assert val_logits.shape == (1406, 6)
    assert test_logits.shape == (1690, 6)

    # Predictions for validation-fitted calibration
    np.save(
        out / "validation_logits.npy",
        val_logits
    )
    np.save(
        out / "validation_labels.npy",
        val_labels
    )
    np.save(
        out / "test_logits.npy",
        test_logits
    )
    np.save(
        out / "test_labels.npy",
        test_labels
    )

    pd.DataFrame(history).to_csv(
        out / "training_history.csv",
        index=False
    )

    result = {
        "model": "CNN",
        "train_size": 5402,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "test_accuracy": test_metrics["accuracy"],
        "test_macro_f1": test_metrics["macro_f1"],
        "test_balanced_accuracy":
            test_metrics["balanced_accuracy"],
        "training_seconds": training_seconds,
        "parameters": params
    }

    result_path.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8"
    )

    print("\n" + "=" * 50)
    print(f"CNN SEED {seed} COMPLETED")
    print("Best epoch:", best_epoch)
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
    print("Saved to:", out)
    print("=" * 50 + "\n")

    return result

# Run the two remaining original seeds
results = []

for seed in [123, 2026]:
    results.append(train_cnn_seed(seed))

print("CNN SEEDS 123 AND 2026 COMPLETED")
