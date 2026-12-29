# ============================================================
# CNN-LSTM — FULL EXPERIMENTS
# 7 sizes × 3 seeds = 21 runs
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

LABELS = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad"
]

label2id = {
    label: i
    for i, label in enumerate(LABELS)
}

BATCH_SIZE = 32
LEARNING_RATE = 1e-3

EPOCHS = 35
PATIENCE = 7

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

CACHE_DIR = "./workspace/ser_logmel_cache"

RESULTS_DIR = (
    "./workspace/cnn_lstm_final_results"
)

RESULTS_FILE = (
    "./workspace/cnn_lstm_all_runs_results.csv"
)

os.makedirs(
    RESULTS_DIR,
    exist_ok=True
)

print("Device:", DEVICE)


# ============================================================
# BASIC CHECK
# ============================================================

assert os.path.exists(
    "./workspace/validation_fixed.csv"
)

assert os.path.exists(
    "./workspace/test_fixed.csv"
)

for size in TRAIN_SIZES:
    assert os.path.exists(
        f"./workspace/train_{size}.csv"
    )

cache_count = len([
    f
    for f in os.listdir(CACHE_DIR)
    if f.endswith(".npy")
])

print(
    "Cached features:",
    cache_count
)

assert cache_count == 8498

print("✅ Data ready")


# ============================================================
# SEEDS
# ============================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# CACHE PATH
# ============================================================

def get_cache_path(row):

    key = (
        f"{row['corpus']}__"
        f"{row['filename']}"
    )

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

        self.df = (
            df.reset_index(drop=True)
        )

    def __len__(self):

        return len(self.df)

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        x = np.load(
            get_cache_path(row)
        )

        # [64,251]
        x = torch.tensor(
            x,
            dtype=torch.float32
        ).unsqueeze(0)

        y = torch.tensor(
            label2id[
                row["emotion"]
            ],
            dtype=torch.long
        )

        return x, y


# ============================================================
# CNN-LSTM MODEL
# ============================================================

class CNN_LSTM_SER(nn.Module):

    def __init__(
        self,
        num_classes=6,
        lstm_hidden=128,
        dropout=0.3
    ):

        super().__init__()

        # CNN feature extractor
        self.cnn = nn.Sequential(

            nn.Conv2d(
                1,
                32,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(32),
            nn.ReLU(),

            nn.MaxPool2d(
                kernel_size=(2, 2)
            ),

            nn.Conv2d(
                32,
                64,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.MaxPool2d(
                kernel_size=(2, 2)
            )
        )

        # Input:
        # 64 mel -> /2 ->32 -> /2 ->16
        # channels =64
        # LSTM feature size = 64*16 =1024

        self.lstm = nn.LSTM(
            input_size=64 * 16,
            hidden_size=lstm_hidden,
            num_layers=1,
            batch_first=True
        )

        self.classifier = nn.Sequential(

            nn.Dropout(dropout),

            nn.Linear(
                lstm_hidden,
                num_classes
            )
        )


    def forward(self, x):

        # Input:
        # [B,1,64,251]

        x = self.cnn(x)

        # approx:
        # [B,64,16,62]

        # time dimension last
        x = x.permute(
            0,
            3,
            1,
            2
        )

        # [B,T,C*F]
        x = x.flatten(
            start_dim=2
        )

        output, _ = self.lstm(x)

        # Temporal mean pooling
        x = output.mean(
            dim=1
        )

        logits = (
            self.classifier(x)
        )

        return logits


# ============================================================
# EVALUATION
# ============================================================

def evaluate_model(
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

            pred = torch.argmax(
                probs,
                dim=1
            )

            y_true.extend(
                y.numpy()
            )

            y_pred.extend(
                pred.cpu().numpy()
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
# FIXED VALIDATION / TEST
# ============================================================

val_df_fixed = pd.read_csv(
    "./workspace/validation_fixed.csv"
)

test_df_fixed = pd.read_csv(
    "./workspace/test_fixed.csv"
)


# ============================================================
# ONE RUN
# ============================================================

def run_cnn_lstm_experiment(
    train_size,
    seed
):

    print("\n" + "=" * 65)

    print(
        f"CNN-LSTM | "
        f"Train size = {train_size} | "
        f"Seed = {seed}"
    )

    print("=" * 65)

    set_seed(seed)

    train_df = pd.read_csv(
        f"./workspace/train_{train_size}.csv"
    )

    train_dataset = CachedSERDataset(
        train_df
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

    # Fresh model each run
    model = CNN_LSTM_SER(
        num_classes=len(LABELS)
    ).to(DEVICE)

    criterion = (
        nn.CrossEntropyLoss()
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    checkpoint_path = os.path.join(
        RESULTS_DIR,
        f"cnn_lstm_{train_size}_"
        f"seed{seed}.pt"
    )

    best_val_f1 = -1
    best_epoch = -1

    patience_counter = 0

    history = []

    start_time = time.time()

    # ========================================================
    # TRAIN
    # ========================================================

    for epoch in range(
        1,
        EPOCHS + 1
    ):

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

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=5.0
            )

            optimizer.step()

            total_loss += (
                loss.item()
                * x.size(0)
            )

        train_loss = (
            total_loss
            / len(train_loader.dataset)
        )

        # ====================================================
        # VALIDATION
        # ====================================================

        val_metrics, _, _, _ = (
            evaluate_model(
                model,
                val_loader
            )
        )

        val_f1 = (
            val_metrics["macro_f1"]
        )

        history.append({

            "epoch":
                epoch,

            "train_loss":
                train_loss,

            "val_macro_f1":
                val_f1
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


        if (
            patience_counter
            >= PATIENCE
        ):

            print(
                "Early stopping."
            )

            break


    training_time = (
        time.time()
        - start_time
    )

    # ========================================================
    # BEST MODEL
    # ========================================================

    model.load_state_dict(
        torch.load(
            checkpoint_path,
            map_location=DEVICE
        )
    )

    # ========================================================
    # TEST
    # ========================================================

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

        "model":
            "CNN-LSTM",

        "train_size":
            train_size,

        "seed":
            seed,

        "best_epoch":
            best_epoch,

        "best_val_macro_f1":
            best_val_f1,

        "accuracy":
            test_metrics[
                "accuracy"
            ],

        "macro_f1":
            test_metrics[
                "macro_f1"
            ],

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

    # Save predictions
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

    pd.DataFrame(
        history
    ).to_csv(
        os.path.join(
            RESULTS_DIR,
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
        round(
            training_time,
            1
        ),
        "sec"
    )

    return result


# ============================================================
# RUN ALL 21
# ============================================================

if os.path.exists(
    RESULTS_FILE
):

    all_results = pd.read_csv(
        RESULTS_FILE
    )

else:

    all_results = pd.DataFrame()


for train_size in TRAIN_SIZES:

    for seed in SEEDS:

        # Skip completed run
        if len(all_results) > 0:

            already_done = (
                (all_results["train_size"] == train_size)
                &
                (all_results["seed"] == seed)
            ).any()

        else:

            already_done = False


        if already_done:

            print(
                f"⏭️ Skip "
                f"{train_size} / {seed}"
            )

            continue


        result = (
            run_cnn_lstm_experiment(
                train_size,
                seed
            )
        )


        all_results = pd.concat(
            [
                all_results,
                pd.DataFrame([result])
            ],
            ignore_index=True
        )


        all_results.to_csv(
            RESULTS_FILE,
            index=False
        )

        print(
            f"✅ SAVED: "
            f"{train_size} | seed {seed}"
        )


print("\n===================================")
print("✅ CNN-LSTM EXPERIMENTS COMPLETE")
print("===================================")