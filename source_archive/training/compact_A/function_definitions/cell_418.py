# ============================================================
# RESTORE ALL CNN DEFINITIONS AFTER RUNTIME RESET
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
# SETTINGS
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

SEEDS = [
    42,
    123,
    2026
]

BATCH_SIZE = 32
LEARNING_RATE = 1e-3
EPOCHS = 20
PATIENCE = 5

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

id2label = {
    i: label
    for label, i in label2id.items()
}

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

CACHE_DIR = "./workspace/ser_logmel_cache"
RESULTS_DIR = "./workspace/cnn_final_results"

os.makedirs(
    RESULTS_DIR,
    exist_ok=True
)

print("Device:", DEVICE)
print("Total planned runs:", len(TRAIN_SIZES) * len(SEEDS))


# ============================================================
# CHECK THAT REQUIRED FILES STILL EXIST
# ============================================================

required_files = [
    "./workspace/train_400.csv",
    "./workspace/train_800.csv",
    "./workspace/train_1200.csv",
    "./workspace/train_2000.csv",
    "./workspace/train_3000.csv",
    "./workspace/train_4000.csv",
    "./workspace/train_5402.csv",
    "./workspace/validation_fixed.csv",
    "./workspace/test_fixed.csv",
]

missing_files = [
    f for f in required_files
    if not os.path.exists(f)
]

if missing_files:
    print("\n❌ Missing CSV files:")
    for f in missing_files:
        print(f)

else:
    print("\n✅ All split CSV files exist.")


if os.path.exists(CACHE_DIR):
    cached_count = len([
        f for f in os.listdir(CACHE_DIR)
        if f.endswith(".npy")
    ])

    print(
        "Cached Log-Mel files:",
        cached_count
    )

else:
    print(
        "\n❌ Cache directory does not exist:",
        CACHE_DIR
    )


# ============================================================
# SEED FUNCTION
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

        self.df = df.reset_index(
            drop=True
        )

    def __len__(self):

        return len(self.df)

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        feature_path = get_cache_path(
            row
        )

        x = np.load(
            feature_path
        )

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
# CNN MODEL
# ============================================================

class CNN_SER(nn.Module):

    def __init__(
        self,
        num_classes=6
    ):

        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(
                1,
                32,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(
                32,
                64,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(
                64,
                128,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d(
                (1, 1)
            )
        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Dropout(
                0.3
            ),

            nn.Linear(
                128,
                num_classes
            )
        )

    def forward(self, x):

        x = self.features(x)

        return self.classifier(x)


# ============================================================
# EVALUATION FUNCTION
# ============================================================

def evaluate_model(
    model,
    loader
):

    model.eval()

    y_true = []
    y_pred = []
    y_prob = []

    softmax = nn.Softmax(
        dim=1
    )

    with torch.no_grad():

        for x, y in loader:

            x = x.to(
                DEVICE
            )

            logits = model(
                x
            )

            probs = softmax(
                logits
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

    y_true = np.array(
        y_true
    )

    y_pred = np.array(
        y_pred
    )

    y_prob = np.array(
        y_prob
    )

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

    per_class_recall = recall_score(
        y_true,
        y_pred,
        labels=list(
            range(len(LABELS))
        ),
        average=None,
        zero_division=0
    )

    for label, value in zip(
        LABELS,
        per_class_recall
    ):

        metrics[
            f"recall_{label}"
        ] = value

    return (
        metrics,
        y_true,
        y_pred,
        y_prob
    )


# ============================================================
# LOAD FIXED VALIDATION + TEST
# ============================================================

val_df_fixed = pd.read_csv(
    "./workspace/validation_fixed.csv"
)

test_df_fixed = pd.read_csv(
    "./workspace/test_fixed.csv"
)


# ============================================================
# ONE CNN EXPERIMENT
# ============================================================

def run_cnn_experiment(
    train_size,
    seed
):

    print("\n" + "=" * 65)

    print(
        f"CNN | Train size = "
        f"{train_size} | "
        f"Seed = {seed}"
    )

    print("=" * 65)

    set_all_seeds(
        seed
    )

    # -------------------------
    # DATA
    # -------------------------

    train_df_run = pd.read_csv(
        f"./workspace/"
        f"train_{train_size}.csv"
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

    generator.manual_seed(
        seed
    )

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

    model = CNN_SER(
        num_classes=len(
            LABELS
        )
    ).to(
        DEVICE
    )

    criterion = (
        nn.CrossEntropyLoss()
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    checkpoint_path = os.path.join(
        RESULTS_DIR,
        f"cnn_{train_size}_"
        f"seed{seed}.pt"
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

            x = x.to(
                DEVICE
            )

            y = y.to(
                DEVICE
            )

            optimizer.zero_grad()

            logits = model(
                x
            )

            loss = criterion(
                logits,
                y
            )

            loss.backward()

            optimizer.step()

            running_loss += (
                loss.item()
                * x.size(0)
            )

        train_loss = (
            running_loss
            / len(
                train_loader.dataset
            )
        )

        # -------------------------
        # VALIDATION
        # -------------------------

        val_metrics, _, _, _ = (
            evaluate_model(
                model,
                val_loader
            )
        )

        val_f1 = val_metrics[
            "macro_f1"
        ]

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

        # -------------------------
        # BEST CHECKPOINT
        # -------------------------

        if val_f1 > best_val_f1:

            best_val_f1 = (
                val_f1
            )

            best_epoch = (
                epoch
            )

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

    # -------------------------
    # BEST MODEL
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
    ) = evaluate_model(
        model,
        test_loader
    )

    result = {

        "model":
            "CNN",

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

        "recall_angry":
            test_metrics[
                "recall_angry"
            ],

        "recall_disgust":
            test_metrics[
                "recall_disgust"
            ],

        "recall_fear":
            test_metrics[
                "recall_fear"
            ],

        "recall_happy":
            test_metrics[
                "recall_happy"
            ],

        "recall_neutral":
            test_metrics[
                "recall_neutral"
            ],

        "recall_sad":
            test_metrics[
                "recall_sad"
            ],

        "training_time_sec":
            training_time,

        "batch_size":
            BATCH_SIZE,

        "learning_rate":
            LEARNING_RATE
    }

    # -------------------------
    # SAVE EVERYTHING
    # -------------------------

    pd.DataFrame(
        history
    ).to_csv(

        os.path.join(
            RESULTS_DIR,
            f"history_"
            f"{train_size}_"
            f"seed{seed}.csv"
        ),

        index=False
    )

    np.save(

        os.path.join(
            RESULTS_DIR,
            f"y_true_"
            f"{train_size}_"
            f"seed{seed}.npy"
        ),

        y_true
    )

    np.save(

        os.path.join(
            RESULTS_DIR,
            f"y_pred_"
            f"{train_size}_"
            f"seed{seed}.npy"
        ),

        y_pred
    )

    np.save(

        os.path.join(
            RESULTS_DIR,
            f"y_prob_"
            f"{train_size}_"
            f"seed{seed}.npy"
        ),

        y_prob
    )

    print(
        "\nTEST Macro-F1:",
        round(
            result[
                "macro_f1"
            ],
            4
        )
    )

    print(
        "Balanced Accuracy:",
        round(
            result[
                "balanced_accuracy"
            ],
            4
        )
    )

    print(
        "Training time:",
        round(
            training_time,
            1
        ),
        "sec"
    )

    return result


print("\n================================")
print("✅ CNN ENVIRONMENT RESTORED")
print("================================")

print("TRAIN_SIZES:", TRAIN_SIZES)
print("SEEDS:", SEEDS)
print("DEVICE:", DEVICE)