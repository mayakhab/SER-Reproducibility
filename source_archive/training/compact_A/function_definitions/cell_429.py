# ============================================================
# RESTORE CNN RUNNER
# Same pipeline used for CNN-400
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

# ============================================================
# CONFIG
# ============================================================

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
EPOCHS = 20
PATIENCE = 5

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CACHE_DIR = "./workspace/ser_logmel_cache"
RESULTS_DIR = "./workspace/cnn_final_results"

os.makedirs(RESULTS_DIR, exist_ok=True)

print("Device:", DEVICE)

# ============================================================
# QUICK CHECK
# ============================================================

cache_count = (
    len([
        f for f in os.listdir(CACHE_DIR)
        if f.endswith(".npy")
    ])
    if os.path.exists(CACHE_DIR)
    else 0
)

print("Cached features:", cache_count)

assert cache_count == 8498, (
    f"Expected 8498 cached features, found {cache_count}"
)

assert os.path.exists("./workspace/validation_fixed.csv")
assert os.path.exists("./workspace/test_fixed.csv")

print("✅ Data + cache available")


# ============================================================
# SEED
# ============================================================

def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# CACHE PATH
# ============================================================

def get_cache_path(row):

    key = f"{row['corpus']}__{row['filename']}"

    name = hashlib.md5(
        key.encode("utf-8")
    ).hexdigest()

    return os.path.join(
        CACHE_DIR,
        name + ".npy"
    )


# ============================================================
# DATASET
# ============================================================

class CachedSERDataset(Dataset):

    def __init__(self, df):
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        x = np.load(
            get_cache_path(row)
        )

        x = torch.tensor(
            x,
            dtype=torch.float32
        ).unsqueeze(0)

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

            nn.Conv2d(
                1, 32,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(
                32, 64,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(
                64, 128,
                kernel_size=3,
                padding=1
            ),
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

        x = self.features(x)

        return self.classifier(x)


# ============================================================
# EVALUATION
# ============================================================

def evaluate_model(model, loader):

    model.eval()

    y_true = []
    y_pred = []
    y_prob = []

    with torch.no_grad():

        for x, y in loader:

            x = x.to(DEVICE)

            logits = model(x)

            probs = torch.softmax(
                logits,
                dim=1
            )

            preds = torch.argmax(
                probs,
                dim=1
            )

            y_true.extend(y.numpy())

            y_pred.extend(
                preds.cpu().numpy()
            )

            y_prob.extend(
                probs.cpu().numpy()
            )

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_prob = np.array(y_prob)

    metrics = {
        "accuracy":
            accuracy_score(
                y_true,
                y_pred
            ),

        "macro_f1":
            f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0
            ),

        "balanced_accuracy":
            balanced_accuracy_score(
                y_true,
                y_pred
            ),

        "macro_precision":
            precision_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0
            ),

        "macro_recall":
            recall_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0
            )
    }

    return metrics, y_true, y_pred, y_prob


# ============================================================
# FIXED VALIDATION / TEST
# ============================================================

val_df_fixed = pd.read_csv(
    "./workspace/validation_fixed.csv"
)

test_df_fixed = pd.read_csv(
    "./workspace/test_fixed.csv"
)


# ============================================================
# ONE CNN RUN
# ============================================================

def run_cnn_experiment(train_size, seed):

    print("\n" + "=" * 60)
    print(
        f"CNN | Train size = {train_size} | Seed = {seed}"
    )
    print("=" * 60)

    set_all_seeds(seed)

    # ----------------------------
    # DATA
    # ----------------------------

    train_df_run = pd.read_csv(
        f"./workspace/train_{train_size}.csv"
    )

    train_dataset = CachedSERDataset(
        train_df_run
    )

    val_dataset = CachedSERDataset(
        val_df_fixed
    )

    test_dataset = CachedSERDataset(
        test_df_fixed
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=generator
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    # ----------------------------
    # FRESH MODEL
    # ----------------------------

    model = CNN_SER(
        num_classes=len(LABELS)
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    checkpoint_path = os.path.join(
        RESULTS_DIR,
        f"cnn_{train_size}_seed{seed}.pt"
    )

    best_val_f1 = -1.0
    best_epoch = -1
    patience_counter = 0

    history = []

    start_time = time.time()

    # ----------------------------
    # TRAIN
    # ----------------------------

    for epoch in range(1, EPOCHS + 1):

        model.train()

        total_loss = 0.0

        for x, y in train_loader:

            x = x.to(DEVICE)
            y = y.to(DEVICE)

            optimizer.zero_grad()

            logits = model(x)

            loss = criterion(
                logits,
                y
            )

            loss.backward()
            optimizer.step()

            total_loss += (
                loss.item() * x.size(0)
            )

        train_loss = (
            total_loss /
            len(train_loader.dataset)
        )

        # ----------------------------
        # VALIDATION
        # ----------------------------

        val_metrics, _, _, _ = evaluate_model(
            model,
            val_loader
        )

        val_f1 = val_metrics["macro_f1"]

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_macro_f1": val_f1
        })

        print(
            f"Epoch {epoch:02d} | "
            f"Loss {train_loss:.4f} | "
            f"Val F1 {val_f1:.4f}"
        )

        if val_f1 > best_val_f1:

            best_val_f1 = val_f1
            best_epoch = epoch

            torch.save(
                model.state_dict(),
                checkpoint_path
            )

            patience_counter = 0

        else:

            patience_counter += 1

        if patience_counter >= PATIENCE:
            print("Early stopping.")
            break


    training_time = time.time() - start_time

    # ----------------------------
    # LOAD BEST MODEL
    # ----------------------------

    model.load_state_dict(
        torch.load(
            checkpoint_path,
            map_location=DEVICE
        )
    )

    # ----------------------------
    # TEST
    # ----------------------------

    (
        test_metrics,
        y_true,
        y_pred,
        y_prob
    ) = evaluate_model(
        model,
        test_loader
    )

    result = {
        "model": "CNN",
        "train_size": train_size,
        "seed": seed,

        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,

        "accuracy":
            test_metrics["accuracy"],

        "macro_f1":
            test_metrics["macro_f1"],

        "balanced_accuracy":
            test_metrics["balanced_accuracy"],

        "macro_precision":
            test_metrics["macro_precision"],

        "macro_recall":
            test_metrics["macro_recall"],

        "training_time_sec":
            training_time
    }

    # Save predictions for later analysis
    np.save(
        os.path.join(
            RESULTS_DIR,
            f"y_true_{train_size}_seed{seed}.npy"
        ),
        y_true
    )

    np.save(
        os.path.join(
            RESULTS_DIR,
            f"y_pred_{train_size}_seed{seed}.npy"
        ),
        y_pred
    )

    np.save(
        os.path.join(
            RESULTS_DIR,
            f"y_prob_{train_size}_seed{seed}.npy"
        ),
        y_prob
    )

    pd.DataFrame(history).to_csv(
        os.path.join(
            RESULTS_DIR,
            f"history_{train_size}_seed{seed}.csv"
        ),
        index=False
    )

    print("\nRESULT")
    print(
        "Macro-F1:",
        round(result["macro_f1"], 4)
    )
    print(
        "Balanced Accuracy:",
        round(
            result["balanced_accuracy"],
            4
        )
    )
    print(
        "Best epoch:",
        best_epoch
    )

    return result


print("\n✅ run_cnn_experiment restored")