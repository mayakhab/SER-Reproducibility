# ============================================================
# LSTM EXPERIMENT PIPELINE
# Same data / splits / seeds as CNN
# ============================================================

import os
import time
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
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

TRAIN_SIZES = [
    400,
    800,
    1200,
    2000,
    3000,
    4000,
    5402
]

SEEDS = [42, 123, 2026]

BATCH_SIZE = 32
LEARNING_RATE = 1e-3

EPOCHS = 20
PATIENCE = 5

LSTM_HIDDEN = 128
LSTM_LAYERS = 2
DROPOUT = 0.3

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

LSTM_RESULTS_DIR = "./workspace/lstm_final_results"

os.makedirs(
    LSTM_RESULTS_DIR,
    exist_ok=True
)

print("Device:", DEVICE)


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_all_seeds(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# LSTM MODEL
#
# Input:
# [batch, 1, mel_bins=64, time=251]
#
# Convert to:
# [batch, time=251, features=64]
# ============================================================

class LSTM_SER(nn.Module):

    def __init__(
        self,
        input_size=64,
        hidden_size=128,
        num_layers=2,
        num_classes=6,
        dropout=0.3
    ):

        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout
        )

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(
                hidden_size,
                num_classes
            )
        )

    def forward(self, x):

        # [B,1,64,251]
        x = x.squeeze(1)

        # [B,251,64]
        x = x.transpose(
            1,
            2
        )

        output, _ = self.lstm(x)

        # Mean temporal pooling
        x = output.mean(dim=1)

        logits = self.classifier(x)

        return logits


# ============================================================
# GENERIC EVALUATION
# ============================================================

def evaluate_lstm(
    model,
    loader
):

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

            y_true.extend(
                y.numpy()
            )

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

    return (
        metrics,
        y_true,
        y_pred,
        y_prob
    )


# ============================================================
# FIXED VAL / TEST
# ============================================================

val_df_fixed = pd.read_csv(
    "./workspace/validation_fixed.csv"
)

test_df_fixed = pd.read_csv(
    "./workspace/test_fixed.csv"
)


# ============================================================
# ONE LSTM EXPERIMENT
# ============================================================

def run_lstm_experiment(
    train_size,
    seed
):

    print("\n" + "=" * 65)

    print(
        f"LSTM | Train size = "
        f"{train_size} | Seed = {seed}"
    )

    print("=" * 65)

    set_all_seeds(seed)

    # -------------------------
    # DATA
    # -------------------------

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

    # -------------------------
    # FRESH MODEL
    # -------------------------

    model = LSTM_SER(
        input_size=64,
        hidden_size=LSTM_HIDDEN,
        num_layers=LSTM_LAYERS,
        num_classes=len(LABELS),
        dropout=DROPOUT
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    checkpoint_path = os.path.join(
        LSTM_RESULTS_DIR,
        f"lstm_{train_size}_seed{seed}.pt"
    )

    best_val_f1 = -1.0
    best_epoch = -1
    patience_counter = 0

    history = []

    start_time = time.time()

    # -------------------------
    # TRAIN
    # -------------------------

    for epoch in range(
        1,
        EPOCHS + 1
    ):

        model.train()

        running_loss = 0.0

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

            # Helps recurrent stability
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=5.0
            )

            optimizer.step()

            running_loss += (
                loss.item()
                * x.size(0)
            )

        train_loss = (
            running_loss /
            len(train_loader.dataset)
        )

        # -------------------------
        # VALIDATION
        # -------------------------

        val_metrics, _, _, _ = (
            evaluate_lstm(
                model,
                val_loader
            )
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


    training_time = (
        time.time() - start_time
    )

    # -------------------------
    # LOAD BEST
    # -------------------------

    model.load_state_dict(
        torch.load(
            checkpoint_path,
            map_location=DEVICE
        )
    )

    # -------------------------
    # TEST
    # -------------------------

    (
        test_metrics,
        y_true,
        y_pred,
        y_prob
    ) = evaluate_lstm(
        model,
        test_loader
    )

    result = {

        "model":
            "LSTM",

        "train_size":
            train_size,

        "seed":
            seed,

        "best_epoch":
            best_epoch,

        "best_val_macro_f1":
            best_val_f1,

        "accuracy":
            test_metrics["accuracy"],

        "macro_f1":
            test_metrics["macro_f1"],

        "balanced_accuracy":
            test_metrics[
                "balanced_accuracy"
            ],

        "macro_precision":
            test_metrics[
                "macro_precision"
            ],

        "macro_recall":
            test_metrics[
                "macro_recall"
            ],

        "training_time_sec":
            training_time
    }

    # Predictions/probabilities
    np.save(
        os.path.join(
            LSTM_RESULTS_DIR,
            f"y_true_{train_size}_seed{seed}.npy"
        ),
        y_true
    )

    np.save(
        os.path.join(
            LSTM_RESULTS_DIR,
            f"y_pred_{train_size}_seed{seed}.npy"
        ),
        y_pred
    )

    np.save(
        os.path.join(
            LSTM_RESULTS_DIR,
            f"y_prob_{train_size}_seed{seed}.npy"
        ),
        y_prob
    )

    pd.DataFrame(
        history
    ).to_csv(
        os.path.join(
            LSTM_RESULTS_DIR,
            f"history_{train_size}_seed{seed}.csv"
        ),
        index=False
    )

    print("\nTEST RESULTS")

    print(
        "Macro-F1:",
        round(
            result["macro_f1"],
            4
        )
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

    print(
        "Time:",
        round(training_time, 1),
        "sec"
    )

    return result


print("\n✅ LSTM runner ready")

test_model = LSTM_SER().to(DEVICE)

print(
    "LSTM parameters:",
    sum(
        p.numel()
        for p in test_model.parameters()
    )
)