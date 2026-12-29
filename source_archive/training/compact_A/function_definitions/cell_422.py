# ============================================================
# FINAL CNN PIPELINE
# ============================================================

import os
import time
import random
import hashlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    precision_score,
    recall_score
)

# ------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEEDS = [42, 123, 2026]

LABELS = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad"
]

label2id = {label: i for i, label in enumerate(LABELS)}

BATCH_SIZE = 32
LEARNING_RATE = 1e-3
MAX_EPOCHS = 20
PATIENCE = 5

CACHE_DIR = "./workspace/ser_logmel_cache"
RESULTS_DIR = "./workspace/cnn_final_results"

os.makedirs(RESULTS_DIR, exist_ok=True)

print("DEVICE:", DEVICE)

# Reproducibility
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

try:
    torch.use_deterministic_algorithms(True, warn_only=True)
except Exception:
    pass


# ============================================================
# VERIFY FILES
# ============================================================

for size in [400, 800, 1200, 2000, 3000, 4000, 5402]:
    assert os.path.exists(f"./workspace/train_{size}.csv")

assert os.path.exists("./workspace/validation_fixed.csv")
assert os.path.exists("./workspace/test_fixed.csv")
assert os.path.exists("./workspace/master_split_clean.csv")

print("✅ Split files verified.")


# ============================================================
# STABLE CACHE KEY
# ============================================================

def sample_key(corpus, filename):
    return f"{corpus}__{filename}"


def cache_path(corpus, filename):
    key = sample_key(corpus, filename)

    hashed = hashlib.md5(
        key.encode("utf-8")
    ).hexdigest()

    return os.path.join(
        CACHE_DIR,
        hashed + ".npy"
    )


# ============================================================
# PRELOAD ALL FEATURES INTO RAM
# This makes repeated training much faster
# ============================================================

master_df = pd.read_csv(
    "./workspace/master_split_clean.csv"
)

feature_bank = {}

print("\nLoading cached features into RAM...")

for _, row in master_df.iterrows():

    key = sample_key(
        row["corpus"],
        row["filename"]
    )

    feature_bank[key] = np.load(
        cache_path(
            row["corpus"],
            row["filename"]
        )
    )

print("✅ Features loaded:", len(feature_bank))


# ============================================================
# DATASET
# ============================================================

class MemorySERDataset(Dataset):

    def __init__(self, df, feature_bank):
        self.df = df.reset_index(drop=True)
        self.feature_bank = feature_bank

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        key = sample_key(
            row["corpus"],
            row["filename"]
        )

        x = torch.from_numpy(
            self.feature_bank[key]
        ).float().unsqueeze(0)

        y = torch.tensor(
            label2id[row["emotion"]],
            dtype=torch.long
        )

        return x, y


# ============================================================
# CNN
# ============================================================

class CNN_SER(nn.Module):

    def __init__(self, num_classes=6):

        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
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
        return self.classifier(
            self.features(x)
        )


# ============================================================
# SEED
# ============================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# EVALUATION
# ============================================================

def evaluate(model, loader):

    model.eval()

    y_true = []
    y_pred = []
    y_prob = []

    with torch.no_grad():

        for x, y in loader:

            x = x.to(
                DEVICE,
                non_blocking=True
            )

            logits = model(x)

            probs = torch.softmax(
                logits,
                dim=1
            )

            preds = probs.argmax(dim=1)

            y_true.extend(
                y.numpy()
            )

            y_pred.extend(
                preds.cpu().numpy()
            )

            y_prob.extend(
                probs.cpu().numpy()
            )

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_prob = np.asarray(y_prob)

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),

        "macro_f1": f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        ),

        "balanced_accuracy": balanced_accuracy_score(
            y_true,
            y_pred
        ),

        "macro_precision": precision_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        ),

        "macro_recall": recall_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        )
    }

    class_recalls = recall_score(
        y_true,
        y_pred,
        labels=list(range(6)),
        average=None,
        zero_division=0
    )

    for label, recall_value in zip(
        LABELS,
        class_recalls
    ):
        metrics[f"recall_{label}"] = recall_value

    return metrics, y_true, y_pred, y_prob


# ============================================================
# FIXED VALIDATION / TEST DATA
# ============================================================

val_df_fixed = pd.read_csv(
    "./workspace/validation_fixed.csv"
)

test_df_fixed = pd.read_csv(
    "./workspace/test_fixed.csv"
)


# ============================================================
# RUN ONE EXPERIMENT
# ============================================================

def run_cnn(train_size, seed):

    print("\n" + "=" * 65)
    print(
        f"CNN | Train size = {train_size} | Seed = {seed}"
    )
    print("=" * 65)

    set_seed(seed)

    train_df = pd.read_csv(
        f"./workspace/train_{train_size}.csv"
    )

    train_dataset = MemorySERDataset(
        train_df,
        feature_bank
    )

    val_dataset = MemorySERDataset(
        val_df_fixed,
        feature_bank
    )

    test_dataset = MemorySERDataset(
        test_df_fixed,
        feature_bank
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    # Fresh model for each run
    model = CNN_SER(
        num_classes=6
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    checkpoint = os.path.join(
        RESULTS_DIR,
        f"cnn_{train_size}_seed{seed}.pt"
    )

    best_val_f1 = -1.0
    best_epoch = 0
    patience_counter = 0

    history = []

    start_time = time.time()

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    for epoch in range(1, MAX_EPOCHS + 1):

        model.train()

        total_loss = 0.0

        for x, y in train_loader:

            x = x.to(
                DEVICE,
                non_blocking=True
            )

            y = y.to(
                DEVICE,
                non_blocking=True
            )

            optimizer.zero_grad()

            logits = model(x)

            loss = criterion(
                logits,
                y
            )

            loss.backward()
            optimizer.step()

            total_loss += (
                loss.item()
                * x.size(0)
            )

        train_loss = (
            total_loss
            / len(train_dataset)
        )

        val_metrics, _, _, _ = evaluate(
            model,
            val_loader
        )

        val_f1 = val_metrics[
            "macro_f1"
        ]

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_macro_f1": val_f1
        })

        print(
            f"Epoch {epoch:02d} | "
            f"Loss {train_loss:.4f} | "
            f"Val Macro-F1 {val_f1:.4f}"
        )

        if val_f1 > best_val_f1:

            best_val_f1 = val_f1
            best_epoch = epoch

            torch.save(
                model.state_dict(),
                checkpoint
            )

            patience_counter = 0

        else:

            patience_counter += 1

        if patience_counter >= PATIENCE:

            print("Early stopping.")
            break


    runtime = time.time() - start_time

    # --------------------------------------------------------
    # LOAD BEST MODEL
    # --------------------------------------------------------

    model.load_state_dict(
        torch.load(
            checkpoint,
            map_location=DEVICE,
            weights_only=True
        )
    )


    # Best validation predictions
    (
        final_val_metrics,
        val_true,
        val_pred,
        val_prob
    ) = evaluate(
        model,
        val_loader
    )


    # Final test
    (
        test_metrics,
        test_true,
        test_pred,
        test_prob
    ) = evaluate(
        model,
        test_loader
    )


    result = {
        "model": "CNN",
        "train_size": train_size,
        "seed": seed,

        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,

        "accuracy": test_metrics["accuracy"],
        "macro_f1": test_metrics["macro_f1"],
        "balanced_accuracy": test_metrics["balanced_accuracy"],
        "macro_precision": test_metrics["macro_precision"],
        "macro_recall": test_metrics["macro_recall"],

        "recall_angry": test_metrics["recall_angry"],
        "recall_disgust": test_metrics["recall_disgust"],
        "recall_fear": test_metrics["recall_fear"],
        "recall_happy": test_metrics["recall_happy"],
        "recall_neutral": test_metrics["recall_neutral"],
        "recall_sad": test_metrics["recall_sad"],

        "runtime_sec": runtime,

        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE
    }


    # --------------------------------------------------------
    # SAVE HISTORY + PROBABILITIES
    # --------------------------------------------------------

    pd.DataFrame(history).to_csv(
        os.path.join(
            RESULTS_DIR,
            f"history_{train_size}_seed{seed}.csv"
        ),
        index=False
    )

    np.save(
        os.path.join(
            RESULTS_DIR,
            f"val_true_{train_size}_seed{seed}.npy"
        ),
        val_true
    )

    np.save(
        os.path.join(
            RESULTS_DIR,
            f"val_prob_{train_size}_seed{seed}.npy"
        ),
        val_prob
    )

    np.save(
        os.path.join(
            RESULTS_DIR,
            f"test_true_{train_size}_seed{seed}.npy"
        ),
        test_true
    )

    np.save(
        os.path.join(
            RESULTS_DIR,
            f"test_pred_{train_size}_seed{seed}.npy"
        ),
        test_pred
    )

    np.save(
        os.path.join(
            RESULTS_DIR,
            f"test_prob_{train_size}_seed{seed}.npy"
        ),
        test_prob
    )


    print("\nBEST EPOCH:", best_epoch)

    print(
        "BEST VAL Macro-F1:",
        round(best_val_f1, 4)
    )

    print(
        "TEST Accuracy:",
        round(
            test_metrics["accuracy"],
            4
        )
    )

    print(
        "TEST Macro-F1:",
        round(
            test_metrics["macro_f1"],
            4
        )
    )

    print(
        "TEST Balanced Accuracy:",
        round(
            test_metrics["balanced_accuracy"],
            4
        )
    )

    print(
        "Runtime:",
        round(runtime, 1),
        "seconds"
    )

    del model

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result


print("\n✅ FINAL CNN PIPELINE READY")