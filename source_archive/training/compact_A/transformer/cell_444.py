# ============================================================
# TRANSFORMER SER — FULL EXPERIMENT
# 7 train sizes × 3 seeds = 21 runs
# ============================================================

import os
import time
import math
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

SEEDS = [
    42,
    123,
    2026
]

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

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

# Training
BATCH_SIZE = 32
LEARNING_RATE = 3e-4

EPOCHS = 35
PATIENCE = 7

# Transformer
D_MODEL = 128
NHEAD = 4
NUM_LAYERS = 2
DIM_FEEDFORWARD = 256
DROPOUT = 0.3

CACHE_DIR = (
    "./workspace/ser_logmel_cache"
)

RESULTS_DIR = (
    "./workspace/transformer_final_results"
)

RESULTS_FILE = (
    "./workspace/"
    "transformer_all_runs_results.csv"
)

os.makedirs(
    RESULTS_DIR,
    exist_ok=True
)

print("Device:", DEVICE)


# ============================================================
# CHECK DATA
# ============================================================

required_files = [
    "./workspace/validation_fixed.csv",
    "./workspace/test_fixed.csv"
]

required_files += [
    f"./workspace/train_{size}.csv"
    for size in TRAIN_SIZES
]

for f in required_files:

    assert os.path.exists(f), (
        f"Missing: {f}"
    )


assert os.path.exists(CACHE_DIR)

cache_count = len([
    f
    for f in os.listdir(CACHE_DIR)
    if f.endswith(".npy")
])

print("Cached features:", cache_count)

assert cache_count == 8498

print("✅ Data ready")


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(
            seed
        )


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
            df.reset_index(
                drop=True
            )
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
        )

        y = torch.tensor(
            label2id[
                row["emotion"]
            ],
            dtype=torch.long
        )

        return x, y


# ============================================================
# POSITIONAL ENCODING
# ============================================================

class PositionalEncoding(nn.Module):

    def __init__(
        self,
        d_model,
        max_len=1000
    ):

        super().__init__()

        position = torch.arange(
            max_len
        ).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(
                0,
                d_model,
                2
            )
            * (
                -math.log(10000.0)
                / d_model
            )
        )

        pe = torch.zeros(
            max_len,
            d_model
        )

        pe[:, 0::2] = torch.sin(
            position * div_term
        )

        pe[:, 1::2] = torch.cos(
            position * div_term
        )

        self.register_buffer(
            "pe",
            pe.unsqueeze(0)
        )

    def forward(self, x):

        return (
            x
            + self.pe[:, :x.size(1)]
        )


# ============================================================
# TRANSFORMER MODEL
# ============================================================

class TransformerSER(nn.Module):

    def __init__(
        self,
        input_dim=64,
        d_model=128,
        nhead=4,
        num_layers=2,
        dim_feedforward=256,
        dropout=0.3,
        num_classes=6
    ):

        super().__init__()

        # 64 Mel bins -> Transformer dimension
        self.input_projection = nn.Linear(
            input_dim,
            d_model
        )

        self.positional_encoding = (
            PositionalEncoding(
                d_model=d_model,
                max_len=1000
            )
        )

        encoder_layer = (
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=(
                    dim_feedforward
                ),
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True
            )
        )

        self.transformer = (
            nn.TransformerEncoder(
                encoder_layer,
                num_layers=num_layers
            )
        )

        self.norm = nn.LayerNorm(
            d_model
        )

        self.classifier = nn.Sequential(

            nn.Dropout(
                dropout
            ),

            nn.Linear(
                d_model,
                num_classes
            )
        )


    def forward(self, x):

        # Original:
        # [B,64,251]

        # Transformer:
        # [B,251,64]
        x = x.transpose(
            1,
            2
        )

        # [B,251,128]
        x = self.input_projection(
            x
        )

        x = (
            self.positional_encoding(
                x
            )
        )

        x = self.transformer(
            x
        )

        x = self.norm(
            x
        )

        # Temporal mean pooling
        x = x.mean(
            dim=1
        )

        logits = (
            self.classifier(
                x
            )
        )

        return logits


# ============================================================
# EVALUATION
# ============================================================

def evaluate_transformer(
    model,
    loader
):

    model.eval()

    y_true = []
    y_pred = []
    y_prob = []

    with torch.no_grad():

        for x, y in loader:

            x = x.to(
                DEVICE
            )

            logits = model(
                x
            )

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
                preds
                .cpu()
                .numpy()
            )

            y_prob.extend(
                probs
                .cpu()
                .numpy()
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
# ONE TRANSFORMER RUN
# ============================================================

def run_transformer_experiment(
    train_size,
    seed
):

    print("\n" + "=" * 70)

    print(
        f"TRANSFORMER | "
        f"Train size = {train_size} | "
        f"Seed = {seed}"
    )

    print("=" * 70)

    set_seed(seed)

    # --------------------------------
    # DATA
    # --------------------------------

    train_df = pd.read_csv(
        f"./workspace/"
        f"train_{train_size}.csv"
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


    # --------------------------------
    # FRESH MODEL
    # --------------------------------

    model = TransformerSER(
        input_dim=64,
        d_model=D_MODEL,
        nhead=NHEAD,
        num_layers=NUM_LAYERS,
        dim_feedforward=(
            DIM_FEEDFORWARD
        ),
        dropout=DROPOUT,
        num_classes=len(LABELS)
    ).to(
        DEVICE
    )


    criterion = (
        nn.CrossEntropyLoss()
    )


    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4
    )


    checkpoint_path = os.path.join(
        RESULTS_DIR,
        f"transformer_"
        f"{train_size}_"
        f"seed{seed}.pt"
    )


    best_val_f1 = -1.0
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
            running_loss
            /
            len(
                train_loader.dataset
            )
        )


        # ====================================================
        # VALIDATION
        # ====================================================

        (
            val_metrics,
            _,
            _,
            _
        ) = evaluate_transformer(
            model,
            val_loader
        )


        val_f1 = (
            val_metrics[
                "macro_f1"
            ]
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


        # ====================================================
        # CHECKPOINT
        # ====================================================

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
        -
        start_time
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
    # FINAL VALIDATION PROBABILITIES
    # Needed later for fusion weight selection
    # ========================================================

    (
        final_val_metrics,
        val_y_true,
        val_y_pred,
        val_y_prob
    ) = evaluate_transformer(
        model,
        val_loader
    )


    # ========================================================
    # TEST
    # ========================================================

    (
        test_metrics,
        test_y_true,
        test_y_pred,
        test_y_prob
    ) = evaluate_transformer(
        model,
        test_loader
    )


    result = {

        "model":
            "Transformer",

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


    # ========================================================
    # SAVE VALIDATION OUTPUTS
    # ========================================================

    np.save(
        os.path.join(
            RESULTS_DIR,
            f"val_y_true_"
            f"{train_size}_"
            f"seed{seed}.npy"
        ),
        val_y_true
    )

    np.save(
        os.path.join(
            RESULTS_DIR,
            f"val_y_prob_"
            f"{train_size}_"
            f"seed{seed}.npy"
        ),
        val_y_prob
    )


    # ========================================================
    # SAVE TEST OUTPUTS
    # ========================================================

    np.save(
        os.path.join(
            RESULTS_DIR,
            f"test_y_true_"
            f"{train_size}_"
            f"seed{seed}.npy"
        ),
        test_y_true
    )

    np.save(
        os.path.join(
            RESULTS_DIR,
            f"test_y_pred_"
            f"{train_size}_"
            f"seed{seed}.npy"
        ),
        test_y_pred
    )

    np.save(
        os.path.join(
            RESULTS_DIR,
            f"test_y_prob_"
            f"{train_size}_"
            f"seed{seed}.npy"
        ),
        test_y_prob
    )


    # ========================================================
    # SAVE HISTORY
    # ========================================================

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
            result[
                "balanced_accuracy"
            ],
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
# Resume-safe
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

        if len(all_results) > 0:

            already_done = (

                (
                    all_results[
                        "train_size"
                    ]
                    == train_size
                )

                &

                (
                    all_results[
                        "seed"
                    ]
                    == seed
                )
            ).any()

        else:

            already_done = False


        if already_done:

            print(
                f"⏭️ Skip: "
                f"{train_size} / "
                f"{seed}"
            )

            continue


        result = (
            run_transformer_experiment(
                train_size,
                seed
            )
        )


        all_results = pd.concat(
            [
                all_results,
                pd.DataFrame(
                    [result]
                )
            ],
            ignore_index=True
        )


        all_results.to_csv(
            RESULTS_FILE,
            index=False
        )


        print(
            f"✅ SAVED → "
            f"Transformer | "
            f"{train_size} | "
            f"seed {seed}"
        )


print("\n===================================")
print("✅ ALL TRANSFORMER RUNS COMPLETE")
print("===================================")