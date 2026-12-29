
# ====================================================
# R2-5 — VERIFIED PAPER CNN-LSTM
# Remaining seeds: 123 and 2026
# ====================================================

import time, json, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

BASE = Path("./workspace/revision")
ROOT = BASE / "cnnlstm_paper_architecture_results"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

assert "VerifiedPaperCNNLSTM" in globals()
assert "PaperCNNLSTMDataset" in globals()
assert "evaluate_paper_cnnlstm" in globals()
assert "mel_bank" in globals()

train_df = pd.read_csv(BASE / "training_indices/train_indices.csv")
val_df = pd.read_csv(BASE / "training_indices/validation_indices.csv")
test_df = pd.read_csv(BASE / "training_indices/test_indices.csv")

def run_verified_cnnlstm(seed):
    out = ROOT / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / f"cnnlstm_5402_seed{seed}.pt"

    if checkpoint.exists() or (out / "result.json").exists():
        raise FileExistsError(
            f"Experiment already exists; refusing overwrite: {out}"
        )

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

    generator = torch.Generator().manual_seed(seed)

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

    model = VerifiedPaperCNNLSTM().to(DEVICE)
    params = sum(p.numel() for p in model.parameters())
    assert params == 610630

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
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

        val_metrics, _, _ = evaluate_paper_cnnlstm(
            model, val_loader
        )
        val_f1 = val_metrics["macro_f1"]
        train_loss = total_loss / len(train_df)

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_macro_f1": val_f1
        })
        pd.DataFrame(history).to_csv(
            out / "training_history.csv", index=False
        )

        print(
            f"Seed {seed} | Epoch {epoch:02d} | "
            f"Loss {train_loss:.4f} | "
            f"Val Macro-F1 {val_f1:.4f}",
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
            print(f"Seed {seed}: Early stopping")
            break

    duration = time.time() - start

    model.load_state_dict(
        torch.load(
            checkpoint,
            map_location=DEVICE,
            weights_only=True
        )
    )

    val_metrics, val_logits, val_labels = (
        evaluate_paper_cnnlstm(model, val_loader)
    )
    test_metrics, test_logits, test_labels = (
        evaluate_paper_cnnlstm(model, test_loader)
    )

    assert val_logits.shape == (1406, 6)
    assert test_logits.shape == (1690, 6)
    assert np.isfinite(val_logits).all()
    assert np.isfinite(test_logits).all()

    assert np.array_equal(
        val_labels, val_df["label_id"].to_numpy()
    )
    assert np.array_equal(
        test_labels, test_df["label_id"].to_numpy()
    )

    np.save(out / "validation_logits.npy", val_logits)
    np.save(out / "validation_labels.npy", val_labels)
    np.save(out / "test_logits.npy", test_logits)
    np.save(out / "test_labels.npy", test_labels)

    result = {
        "model": "CNN-LSTM",
        "seed": seed,
        "train_size": 5402,
        "parameters": params,
        "architecture": (
            "Conv32-64; flatten channels*frequency; "
            "1024-input, hidden-128, 1-layer "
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
            "Revision log-Mel cache; original "
            "audio/preprocessing identity not verified"
        )
    }

    (out / "result.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8"
    )

    print(f"\nVERIFIED PAPER CNN-LSTM SEED {seed} COMPLETED")
    print("Best epoch:", best_epoch)
    print("Test Macro-F1:", round(test_metrics["macro_f1"], 4))
    print("Test Accuracy:", round(test_metrics["accuracy"], 4))
    print("Training seconds:", round(duration, 1))
    print("CHECKPOINT AND LOGITS SAVED\n")

    return result

for seed in [123, 2026]:
    run_verified_cnnlstm(seed)

# Final summary across all three seeds
results = []
for seed in [42, 123, 2026]:
    with open(
        ROOT / f"seed{seed}" / "result.json",
        encoding="utf-8"
    ) as f:
        results.append(json.load(f))

scores = np.array([
    row["test_macro_f1"] for row in results
])

print("=" * 50)
print("VERIFIED PAPER CNN-LSTM — ALL THREE SEEDS COMPLETED")
print("Test Macro-F1 per seed:", np.round(scores, 4))
print(
    "Mean ± SD:",
    f"{scores.mean():.4f} ± {scores.std(ddof=1):.4f}"
)
print("Original paper: 0.6008 ± 0.0047")
