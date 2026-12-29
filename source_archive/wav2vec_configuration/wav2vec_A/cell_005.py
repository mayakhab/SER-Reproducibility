# ============================================================
# WAV2VEC2 RUNNER SETUP
# Do NOT start the 21 runs yet
# ============================================================

import os
import gc
import math
import time
import random

import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader

from transformers import (
    AutoFeatureExtractor,
    AutoModelForAudioClassification,
    get_linear_schedule_with_warmup
)

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    precision_score,
    recall_score
)

# ============================================================
# REQUIRED FILE CHECK
# ============================================================

required_files = [
    "./workspace/master_split_clean.csv",
    "./workspace/validation_fixed.csv",
    "./workspace/test_fixed.csv",
    "./workspace/train_400.csv",
    "./workspace/train_800.csv",
    "./workspace/train_1200.csv",
    "./workspace/train_2000.csv",
    "./workspace/train_3000.csv",
    "./workspace/train_4000.csv",
    "./workspace/train_5402.csv",
    "./workspace/wav2vec_waveforms.npy",
    "./workspace/wav2vec_waveform_index.csv"
]

missing = [
    f for f in required_files
    if not os.path.exists(f)
]

if missing:
    print("❌ Missing:")
    for f in missing:
        print(f)
    raise FileNotFoundError(
        "Required files are missing."
    )

print("✅ All data files found")


# ============================================================
# CONFIG
# ============================================================

MODEL_NAME = "facebook/wav2vec2-base"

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

id2label = {
    i: label
    for label, i in label2id.items()
}

DEVICE = torch.device("cuda")

assert torch.cuda.is_available()

print(
    "GPU:",
    torch.cuda.get_device_name(0)
)

# T4-safe
BATCH_SIZE = 4

GRAD_ACCUM = 4
# effective batch = 16

LEARNING_RATE = 3e-5

MAX_EPOCHS = 10

PATIENCE = 2

RESULTS_DIR = (
    "./workspace/wav2vec2_final_results"
)

RESULTS_FILE = (
    "./workspace/wav2vec2_all_runs_results.csv"
)

WAVE_CACHE_PATH = (
    "./workspace/wav2vec_waveforms.npy"
)

WAVE_INDEX_PATH = (
    "./workspace/wav2vec_waveform_index.csv"
)

os.makedirs(
    RESULTS_DIR,
    exist_ok=True
)


# ============================================================
# FEATURE EXTRACTOR
# ============================================================

feature_extractor = (
    AutoFeatureExtractor.from_pretrained(
        MODEL_NAME
    )
)

print(
    "Sampling rate:",
    feature_extractor.sampling_rate
)

assert (
    feature_extractor.sampling_rate
    == 16000
)


# ============================================================
# VERIFY WAVE CACHE
# ============================================================

wave_cache_check = np.load(
    WAVE_CACHE_PATH,
    mmap_mode="r"
)

assert (
    wave_cache_check.shape
    == (8498, 64000)
)

print(
    "Wave cache:",
    wave_cache_check.shape
)

del wave_cache_check


# ============================================================
# INDEX
# ============================================================

wave_index_df = pd.read_csv(
    WAVE_INDEX_PATH
)

KEY_TO_INDEX = dict(
    zip(
        wave_index_df["sample_key"],
        wave_index_df["wave_index"]
    )
)

assert len(KEY_TO_INDEX) == 8498

print(
    "Wave index:",
    len(KEY_TO_INDEX)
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

assert len(val_df_fixed) == 1406
assert len(test_df_fixed) == 1690

print(
    "Validation:",
    len(val_df_fixed)
)

print(
    "Test:",
    len(test_df_fixed)
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ============================================================
# DATASET
# ============================================================

class Wav2VecDataset(Dataset):

    def __init__(self, df):

        self.df = (
            df
            .reset_index(drop=True)
            .copy()
        )

        self.cache = np.load(
            WAVE_CACHE_PATH,
            mmap_mode="r"
        )

    def __len__(self):

        return len(self.df)

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        key = (
            f"{row['corpus']}__"
            f"{row['filename']}"
        )

        wave_idx = KEY_TO_INDEX[key]

        waveform = np.array(
            self.cache[wave_idx],
            dtype=np.float32,
            copy=True
        )

        label = label2id[
            row["emotion"]
        ]

        return waveform, label


# ============================================================
# COLLATE
# ============================================================

def collate_w2v(batch):

    waveforms = [
        x[0]
        for x in batch
    ]

    labels = torch.tensor(
        [
            x[1]
            for x in batch
        ],
        dtype=torch.long
    )

    processed = feature_extractor(
        waveforms,
        sampling_rate=16000,
        padding=True,
        return_attention_mask=False,
        return_tensors="pt"
    )

    return (
        processed["input_values"],
        labels
    )


# ============================================================
# EVALUATION
# ============================================================

def evaluate_w2v(
    model,
    loader
):

    model.eval()

    y_true = []
    y_pred = []
    y_prob = []

    with torch.no_grad():

        for input_values, labels in loader:

            input_values = input_values.to(
                DEVICE,
                non_blocking=True
            )

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16
            ):

                logits = model(
                    input_values=input_values
                ).logits

            probs = torch.softmax(
                logits,
                dim=1
            )

            preds = probs.argmax(
                dim=1
            )

            y_true.extend(
                labels.numpy()
            )

            y_pred.extend(
                preds.cpu().numpy()
            )

            y_prob.extend(
                probs.float().cpu().numpy()
            )

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_prob = np.asarray(y_prob)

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
# ONE EXPERIMENT
# ============================================================

def run_w2v(
    train_size,
    seed
):

    print("\n" + "=" * 65)

    print(
        f"WAV2VEC2 | "
        f"SIZE={train_size} | "
        f"SEED={seed}"
    )

    print("=" * 65)

    set_seed(seed)

    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    train_df = pd.read_csv(
        f"./workspace/train_{train_size}.csv"
    )

    generator = torch.Generator()

    generator.manual_seed(seed)

    train_loader = DataLoader(
        Wav2VecDataset(train_df),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        collate_fn=collate_w2v,
        num_workers=0,
        pin_memory=True
    )

    val_loader = DataLoader(
        Wav2VecDataset(
            val_df_fixed
        ),
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_w2v,
        num_workers=0,
        pin_memory=True
    )

    test_loader = DataLoader(
        Wav2VecDataset(
            test_df_fixed
        ),
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_w2v,
        num_workers=0,
        pin_memory=True
    )

    # --------------------------------------------------------
    # FRESH MODEL
    # --------------------------------------------------------

    model = (
        AutoModelForAudioClassification
        .from_pretrained(
            MODEL_NAME,
            num_labels=6,
            label2id=label2id,
            id2label=id2label,
            ignore_mismatched_sizes=True
        )
        .to(DEVICE)
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    steps_per_epoch = math.ceil(
        len(train_loader)
        / GRAD_ACCUM
    )

    total_steps = (
        steps_per_epoch
        * MAX_EPOCHS
    )

    warmup_steps = int(
        total_steps * 0.10
    )

    scheduler = (
        get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=
                warmup_steps,
            num_training_steps=
                total_steps
        )
    )

    scaler = torch.amp.GradScaler(
        "cuda"
    )

    checkpoint = (
        f"./workspace/"
        f"BEST_W2V_"
        f"{train_size}_"
        f"{seed}.pt"
    )

    best_val_f1 = -1
    best_epoch = -1

    patience_counter = 0

    history = []

    start_time = time.time()

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    for epoch in range(
        1,
        MAX_EPOCHS + 1
    ):

        model.train()

        optimizer.zero_grad(
            set_to_none=True
        )

        total_loss = 0.0

        for step, (
            input_values,
            labels
        ) in enumerate(
            train_loader,
            start=1
        ):

            input_values = (
                input_values.to(
                    DEVICE,
                    non_blocking=True
                )
            )

            labels = labels.to(
                DEVICE,
                non_blocking=True
            )

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16
            ):

                output = model(
                    input_values=
                        input_values,
                    labels=labels
                )

                raw_loss = output.loss

                loss = (
                    raw_loss
                    / GRAD_ACCUM
                )

            scaler.scale(
                loss
            ).backward()

            total_loss += (
                raw_loss.item()
                * labels.size(0)
            )

            if (
                step % GRAD_ACCUM == 0
                or
                step == len(train_loader)
            ):

                scaler.unscale_(
                    optimizer
                )

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0
                )

                scaler.step(
                    optimizer
                )

                scaler.update()

                optimizer.zero_grad(
                    set_to_none=True
                )

                scheduler.step()

        train_loss = (
            total_loss
            / len(train_df)
        )

        val_metrics, _, _, _ = (
            evaluate_w2v(
                model,
                val_loader
            )
        )

        val_f1 = (
            val_metrics["macro_f1"]
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_macro_f1": val_f1
        })

        print(
            f"Epoch {epoch:02d} | "
            f"Loss={train_loss:.4f} | "
            f"Val Macro-F1="
            f"{val_f1:.4f}"
        )

        # validation-based checkpoint only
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

    # --------------------------------------------------------
    # LOAD BEST VALIDATION CHECKPOINT
    # --------------------------------------------------------

    model.load_state_dict(
        torch.load(
            checkpoint,
            map_location=DEVICE,
            weights_only=True
        )
    )

    # --------------------------------------------------------
    # FINAL VALIDATION
    # --------------------------------------------------------

    (
        _,
        val_true,
        val_pred,
        val_prob
    ) = evaluate_w2v(
        model,
        val_loader
    )

    # --------------------------------------------------------
    # FINAL TEST — only after model selection
    # --------------------------------------------------------

    (
        test_metrics,
        test_true,
        test_pred,
        test_prob
    ) = evaluate_w2v(
        model,
        test_loader
    )

    result = {
        "model": "Wav2Vec2",
        "train_size": train_size,
        "seed": seed,
        "best_epoch": best_epoch,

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

    # --------------------------------------------------------
    # SAVE PROBABILITIES FOR FUSION
    # --------------------------------------------------------

    prefix = os.path.join(
        RESULTS_DIR,
        f"{train_size}_seed{seed}"
    )

    np.save(
        prefix + "_val_true.npy",
        val_true
    )

    np.save(
        prefix + "_val_prob.npy",
        val_prob
    )

    np.save(
        prefix + "_test_true.npy",
        test_true
    )

    np.save(
        prefix + "_test_pred.npy",
        test_pred
    )

    np.save(
        prefix + "_test_prob.npy",
        test_prob
    )

    pd.DataFrame(
        history
    ).to_csv(
        prefix + "_history.csv",
        index=False
    )

    # Save full-data model only
    if train_size == 5402:

        torch.save(
            model.state_dict(),
            prefix + "_model.pt"
        )

    # delete temporary checkpoint
    if os.path.exists(checkpoint):
        os.remove(checkpoint)

    print("\nTEST RESULTS")

    print(
        "Accuracy:",
        round(
            result["accuracy"],
            4
        )
    )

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
        "Best Epoch:",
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

    # --------------------------------------------------------
    # CLEAN GPU
    # --------------------------------------------------------

    del model
    del optimizer
    del scheduler
    del train_loader
    del val_loader
    del test_loader

    gc.collect()

    torch.cuda.empty_cache()

    return result


print("\n==============================")
print("✅ WAV2VEC2 RUNNER READY")
print("==============================")