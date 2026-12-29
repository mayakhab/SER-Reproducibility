
# ============================================================
# SER MAJOR REVISION — R2-3
# MELD CROSS-DATASET GENERALIZATION
# 4 original architectures x 3 seeds = 12 evaluations
# EXTERNAL TEST ONLY — NO TRAINING
# ============================================================

import os
import math
import json
import gc
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report
)

pass  # Historical Colab mount omitted.

# ============================================================
# 1. PATHS AND DEVICE
# ============================================================

MOUNT = "./workspace"

if not os.path.ismount(MOUNT):
    pass  # Historical Colab mount omitted.

BASE = Path(MOUNT) / "revision"
MELD = BASE / "third_dataset_MELD"

OUT = MELD / "cross_dataset_evaluation"
OUT.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

if DEVICE.type == "cpu":
    torch.set_num_threads(min(4, os.cpu_count() or 2))

SEEDS = [42, 123, 2026]
BATCH_SIZE = 32

EMOTIONS = [
    "angry", "disgust", "fear",
    "happy", "neutral", "sad"
]

print("=" * 65)
print("MELD EXTERNAL EVALUATION")
print("=" * 65)
print("Device:", DEVICE)
print("Seeds:", SEEDS)
print("Batch size:", BATCH_SIZE)

# ============================================================
# 2. LOAD MELD TEST FEATURES
# ============================================================

X = np.load(
    MELD / "meld_test_logmel_64x251.npy",
    mmap_mode="r"
)

y = np.load(
    MELD / "meld_test_labels.npy"
).astype(np.int64)

manifest = pd.read_csv(
    MELD / "meld_test_evaluation_index.csv"
)

assert X.shape == (2329, 64, 251)
assert y.shape == (2329,)
assert len(manifest) == 2329

assert np.isfinite(X).all()
assert np.isin(y, np.arange(6)).all()

assert np.array_equal(
    y,
    manifest["label_id"].to_numpy(dtype=np.int64)
)

# Copy once into CPU memory.
X_tensor = torch.from_numpy(
    np.array(X, dtype=np.float32, copy=True)
)

y_tensor = torch.from_numpy(y)

loader = DataLoader(
    TensorDataset(X_tensor, y_tensor),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("MELD samples:", len(y))
print("Input shape:", X.shape)
print("Label order:", EMOTIONS)

# ============================================================
# 3. CNN — VERIFIED PAPER ARCHITECTURE
# ============================================================

class PaperCNN(nn.Module):

    def __init__(self):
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
            nn.ReLU()
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, 6)
        )

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)

# ============================================================
# 4. LSTM — VERIFIED PAPER ARCHITECTURE
# ============================================================

class PaperLSTM(nn.Module):

    def __init__(self):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=128,
            num_layers=2,
            batch_first=True
        )

        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(128, 6)
        )

    def forward(self, x):
        x = x.transpose(1, 2)
        x, _ = self.lstm(x)
        x = x.mean(dim=1)
        return self.classifier(x)

# ============================================================
# 5. CNN-LSTM — VERIFIED PAPER ARCHITECTURE
# ============================================================

class PaperCNNLSTM(nn.Module):

    def __init__(self):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.lstm = nn.LSTM(
            input_size=1024,
            hidden_size=128,
            num_layers=1,
            batch_first=True
        )

        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(128, 6)
        )

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.cnn(x)
        x = x.permute(0, 3, 1, 2).contiguous()
        x = x.reshape(x.size(0), x.size(1), -1)
        x, _ = self.lstm(x)
        x = x.mean(dim=1)
        return self.classifier(x)

# ============================================================
# 6. TRANSFORMER — VERIFIED PAPER ARCHITECTURE
# ============================================================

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

        self.register_buffer(
            "pe",
            pe.unsqueeze(0)
        )

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

class PaperTransformer(nn.Module):

    def __init__(self, max_len=1000):
        super().__init__()

        self.input_projection = nn.Linear(64, 128)

        self.positional_encoding = PaperPositionalEncoding(
            128, max_len
        )

        layer = nn.TransformerEncoderLayer(
            d_model=128,
            nhead=4,
            dim_feedforward=256,
            dropout=0.3,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )

        self.transformer = nn.TransformerEncoder(
            layer,
            num_layers=2
        )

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
        x = x.mean(dim=1)
        return self.classifier(x)

# ============================================================
# 7. MODEL PATHS
# ============================================================

MODEL_INFO = {
    "CNN": {
        "folder": "cnn_revision_results",
        "prefix": "cnn",
        "class": PaperCNN,
        "parameters": 93894
    },
    "LSTM": {
        "folder": "lstm_paper_architecture_results",
        "prefix": "lstm",
        "class": PaperLSTM,
        "parameters": 232198
    },
    "CNN-LSTM": {
        "folder": "cnnlstm_paper_architecture_results",
        "prefix": "cnnlstm",
        "class": PaperCNNLSTM,
        "parameters": 610630
    },
    "Transformer": {
        "folder": "transformer_paper_architecture_results",
        "prefix": "transformer",
        "class": PaperTransformer,
        "parameters": 274310
    }
}

# ============================================================
# 8. LOAD CHECKPOINT
# ============================================================

def load_saved_model(name, seed):

    info = MODEL_INFO[name]

    checkpoint = (
        BASE
        / info["folder"]
        / f"seed{seed}"
        / f"{info['prefix']}_5402_seed{seed}.pt"
    )

    assert checkpoint.is_file(), (
        f"Checkpoint missing: {checkpoint}"
    )

    state = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=True
    )

    if name == "Transformer":
        max_len = int(
            state["positional_encoding.pe"].shape[1]
        )
        model = PaperTransformer(max_len=max_len)
    else:
        model = info["class"]()

    # Require exact architecture match.
    model.load_state_dict(state, strict=True)

    count = sum(
        p.numel() for p in model.parameters()
    )

    assert count == info["parameters"], (
        f"{name}: parameter mismatch {count}"
    )

    model.to(DEVICE)
    model.eval()

    return model

# ============================================================
# 9. EVALUATION FUNCTION
# ============================================================

@torch.inference_mode()
def predict(model):

    logits_batches = []
    label_batches = []

    for features, labels in loader:

        features = features.to(DEVICE)

        output = model(features)

        logits_batches.append(
            output.detach().cpu().numpy()
        )

        label_batches.append(
            labels.numpy()
        )

    logits = np.concatenate(
        logits_batches, axis=0
    )

    labels = np.concatenate(
        label_batches, axis=0
    )

    assert logits.shape == (2329, 6)
    assert np.array_equal(labels, y)
    assert np.isfinite(logits).all()

    return logits

# ============================================================
# 10. ALL MODELS / ALL SEEDS
# ============================================================

results = []
class_results = []

for model_name in MODEL_INFO:

    print("\n" + "=" * 65)
    print("MODEL:", model_name)
    print("=" * 65, flush=True)

    for seed in SEEDS:

        print(
            f"Evaluating {model_name} Seed {seed}...",
            flush=True
        )

        model = load_saved_model(
            model_name, seed
        )

        logits = predict(model)
        predictions = logits.argmax(axis=1)

        metrics = {
            "Model": model_name,
            "Seed": seed,
            "Dataset": "MELD",
            "Split": "test",
            "N_Samples": len(y),

            "Accuracy": accuracy_score(
                y, predictions
            ),

            "Macro_F1": f1_score(
                y,
                predictions,
                average="macro",
                labels=list(range(6)),
                zero_division=0
            ),

            "Balanced_Accuracy": balanced_accuracy_score(
                y, predictions
            ),

            "Weighted_F1": f1_score(
                y,
                predictions,
                average="weighted",
                zero_division=0
            )
        }

        results.append(metrics)

        # Detailed class metrics
        report = classification_report(
            y,
            predictions,
            labels=list(range(6)),
            target_names=EMOTIONS,
            zero_division=0,
            output_dict=True
        )

        for emotion in EMOTIONS:
            class_results.append({
                "Model": model_name,
                "Seed": seed,
                "Emotion": emotion,
                "Precision": report[emotion]["precision"],
                "Recall": report[emotion]["recall"],
                "F1": report[emotion]["f1-score"],
                "Support": report[emotion]["support"]
            })

        # Confusion matrix
        matrix = confusion_matrix(
            y,
            predictions,
            labels=list(range(6))
        )

        pd.DataFrame(
            matrix,
            index=EMOTIONS,
            columns=EMOTIONS
        ).to_csv(
            OUT /
            f"{MODEL_INFO[model_name]['prefix']}_seed{seed}_confusion.csv"
        )

        # Save raw evidence
        prefix = MODEL_INFO[model_name]["prefix"]

        np.save(
            OUT / f"{prefix}_seed{seed}_meld_logits.npy",
            logits
        )

        np.save(
            OUT / f"{prefix}_seed{seed}_meld_predictions.npy",
            predictions
        )

        print(
            f"Seed {seed} | "
            f"Accuracy={metrics['Accuracy']:.4f} | "
            f"Macro-F1={metrics['Macro_F1']:.4f} | "
            f"Balanced Acc={metrics['Balanced_Accuracy']:.4f}",
            flush=True
        )

        del model
        gc.collect()

        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

# ============================================================
# 11. SAVE PER-SEED RESULTS
# ============================================================

per_seed = pd.DataFrame(results)
per_class = pd.DataFrame(class_results)

per_seed_path = OUT / "meld_external_test_per_seed.csv"
per_class_path = OUT / "meld_external_test_per_class.csv"

per_seed.to_csv(per_seed_path, index=False)
per_class.to_csv(per_class_path, index=False)

# ============================================================
# 12. AGGREGATE THREE-SEED RESULTS
# ============================================================

summary_rows = []

for model_name in MODEL_INFO:

    subset = per_seed[
        per_seed["Model"] == model_name
    ]

    row = {
        "Model": model_name,
        "N_Seeds": len(subset),
        "N_Test_Samples": 2329
    }

    for metric in [
        "Accuracy",
        "Macro_F1",
        "Balanced_Accuracy",
        "Weighted_F1"
    ]:
        row[f"{metric}_Mean"] = subset[metric].mean()
        row[f"{metric}_SD"] = subset[metric].std(
            ddof=1
        )

    summary_rows.append(row)

summary = pd.DataFrame(summary_rows)

summary_path = OUT / "meld_external_test_summary.csv"
summary.to_csv(summary_path, index=False)

# ============================================================
# 13. PRINT FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("MELD CROSS-DATASET — ALL 12 RUNS COMPLETED")
print("=" * 70)

print(
    per_seed[
        ["Model", "Seed", "Accuracy",
         "Macro_F1", "Balanced_Accuracy"]
    ].round(4).to_string(index=False)
)

print("\n" + "=" * 70)
print("THREE-SEED SUMMARY")
print("=" * 70)

for _, row in summary.iterrows():

    print(
        f"{row['Model']:12s} | "
        f"Macro-F1: "
        f"{row['Macro_F1_Mean']:.4f} ± "
        f"{row['Macro_F1_SD']:.4f} | "
        f"Accuracy: "
        f"{row['Accuracy_Mean']:.4f} ± "
        f"{row['Accuracy_SD']:.4f} | "
        f"Balanced Acc: "
        f"{row['Balanced_Accuracy_Mean']:.4f} ± "
        f"{row['Balanced_Accuracy_SD']:.4f}"
    )

print("\nSaved results:", OUT)
print("MELD EXTERNAL EVALUATION COMPLETED")
