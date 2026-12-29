# ============================================================
# WAV2VEC2 TRAINING PIPELINE
# SAME PROTOCOL AS PREVIOUS OFFICIAL RUNS
# ============================================================

import os
import gc
import math
import time
import random
import warnings

import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader

from transformers import (
    AutoFeatureExtractor,
    Wav2Vec2ForSequenceClassification,
    get_linear_schedule_with_warmup
)

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    precision_score,
    recall_score
)

warnings.filterwarnings("ignore")

# ============================================================
# 1. GPU CHECK
# ============================================================

print("=" * 70)
print("WAV2VEC2 TRAINING PIPELINE")
print("=" * 70)

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if not torch.cuda.is_available():
    raise RuntimeError(
        "❌ GPU not available. Do not start Wav2Vec2 training."
    )

DEVICE = torch.device("cuda")

print("GPU:", torch.cuda.get_device_name(0))


# ============================================================
# 2. CONFIG
# ============================================================

MODEL_NAME = "facebook/wav2vec2-base"

LABELS = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad"
]

NUM_LABELS = len(LABELS)

label2id = {
    label: i
    for i, label in enumerate(LABELS)
}

id2label = {
    i: label
    for label, i in label2id.items()
}

# SAME OFFICIAL PROTOCOL
BATCH_SIZE = 4
GRAD_ACCUM = 4

EFFECTIVE_BATCH_SIZE = (
    BATCH_SIZE * GRAD_ACCUM
)

LEARNING_RATE = 3e-5

MAX_EPOCHS = 15
PATIENCE = 3

WEIGHT_DECAY = 0.0
GRAD_CLIP = 1.0

WARMUP_RATIO = 0.10

SAMPLE_RATE = 16000
MAX_SAMPLES = 64000

# ============================================================
# 3. FILES
# ============================================================

WAVE_CACHE_PATH = (
    "./workspace/wav2vec_waveforms.npy"
)

WAVE_INDEX_PATH = (
    "./workspace/wav2vec_waveform_index.csv"
)

VAL_FILE = (
    "./workspace/validation_fixed.csv"
)

TEST_FILE = (
    "./workspace/test_fixed.csv"
)

RESULTS_DIR = (
    "./workspace/wav2vec2_final_results"
)

RESULTS_FILE = (
    "./workspace/wav2vec2_all_runs_results.csv"
)

os.makedirs(
    RESULTS_DIR,
    exist_ok=True
)


# ============================================================
# 4. FILE CHECK
# ============================================================

required_files = [
    WAVE_CACHE_PATH,
    WAVE_INDEX_PATH,
    VAL_FILE,
    TEST_FILE,
    "./workspace/train_3000.csv",
    "./workspace/train_4000.csv",
    "./workspace/train_5402.csv"
]

missing = [
    f for f in required_files
    if not os.path.exists(f)
]

if missing:

    print("\n❌ Missing files:")

    for f in missing:
        print(f)

    raise FileNotFoundError(
        "Required files are missing."
    )

print("\n✅ All required files found")


# ============================================================
# 5. LOAD CACHE INDEX
# ============================================================

wave_index_df = pd.read_csv(
    WAVE_INDEX_PATH
)

assert len(wave_index_df) == 8498

assert (
    wave_index_df[
        "sample_key"
    ]
    .duplicated()
    .sum()
    == 0
)

KEY_TO_INDEX = dict(
    zip(
        wave_index_df[
            "sample_key"
        ],
        wave_index_df[
            "wave_index"
        ]
    )
)

wave_check = np.load(
    WAVE_CACHE_PATH,
    mmap_mode="r"
)

assert wave_check.shape == (
    8498,
    64000
)

del wave_check


# ============================================================
# 6. LOAD FIXED VAL / TEST
# ============================================================

val_df_fixed = pd.read_csv(
    VAL_FILE
)

test_df_fixed = pd.read_csv(
    TEST_FILE
)

assert len(val_df_fixed) == 1406
assert len(test_df_fixed) == 1690

print(
    "Validation samples:",
    len(val_df_fixed)
)

print(
    "Test samples:",
    len(test_df_fixed)
)


# ============================================================
# 7. VERIFY TRAIN FILES
# ============================================================

for size in [
    3000,
    4000,
    5402
]:

    df_tmp = pd.read_csv(
        f"./workspace/train_{size}.csv"
    )

    assert len(df_tmp) == size

    print(
        f"Train {size}:",
        len(df_tmp),
        "✅"
    )


# ============================================================
# 8. FEATURE EXTRACTOR
# ============================================================

print(
    "\nLoading feature extractor..."
)

feature_extractor = (
    AutoFeatureExtractor
    .from_pretrained(
        MODEL_NAME
    )
)

print(
    "✅ Feature extractor loaded"
)


# ============================================================
# 9. REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    torch.cuda.manual_seed_all(seed)

    # reproducibility settings
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# 10. DATASET
# ============================================================

class Wav2VecDataset(Dataset):

    def __init__(self, df):

        self.df = (
            df
            .reset_index(drop=True)
            .copy()
        )

        # Memory-mapped cache
        self.cache = np.load(
            WAVE_CACHE_PATH,
            mmap_mode="r"
        )

    def __len__(self):

        return len(self.df)

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        sample_key = row[
            "sample_key"
        ]

        wave_index = KEY_TO_INDEX[
            sample_key
        ]

        waveform = np.array(
            self.cache[
                wave_index
            ],
            dtype=np.float32,
            copy=True
        )

        label = label2id[
            row["emotion"]
        ]

        return waveform, label


# ============================================================
# 11. COLLATE FUNCTION
# ============================================================

def collate_wav2vec(batch):

    waveforms = [
        item[0]
        for item in batch
    ]

    labels = torch.tensor(
        [
            item[1]
            for item in batch
        ],
        dtype=torch.long
    )

    inputs = feature_extractor(
        waveforms,
        sampling_rate=SAMPLE_RATE,
        padding=True,
        return_attention_mask=False,
        return_tensors="pt"
    )

    return (
        inputs[
            "input_values"
        ],
        labels
    )


# ============================================================
# 12. EVALUATION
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

        for (
            input_values,
            labels
        ) in loader:

            input_values = (
                input_values
                .to(
                    DEVICE,
                    non_blocking=True
                )
            )

            # AMP inference
            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16
            ):

                outputs = model(
                    input_values=
                        input_values
                )

                logits = (
                    outputs.logits
                )

            probabilities = (
                torch.softmax(
                    logits,
                    dim=1
                )
            )

            predictions = (
                probabilities
                .argmax(dim=1)
            )

            y_true.extend(
                labels.numpy()
            )

            y_pred.extend(
                predictions
                .cpu()
                .numpy()
            )

            y_prob.extend(
                probabilities
                .float()
                .cpu()
                .numpy()
            )

    y_true = np.asarray(
        y_true
    )

    y_pred = np.asarray(
        y_pred
    )

    y_prob = np.asarray(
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
# 13. MAIN TRAINING FUNCTION
# ============================================================

def run_wav2vec2(
    train_size,
    seed
):

    print(
        "\n"
        + "=" * 70
    )

    print(
        f"WAV2VEC2 | "
        f"SIZE={train_size} | "
        f"SEED={seed}"
    )

    print(
        "=" * 70
    )


    # --------------------------------------------------------
    # SEED
    # --------------------------------------------------------

    set_seed(seed)


    # --------------------------------------------------------
    # LOAD TRAIN DATA
    # --------------------------------------------------------

    train_df = pd.read_csv(
        f"./workspace/"
        f"train_{train_size}.csv"
    )

    assert len(train_df) == train_size


    # --------------------------------------------------------
    # DATA LOADERS
    # --------------------------------------------------------

    generator = (
        torch.Generator()
    )

    generator.manual_seed(
        seed
    )


    train_loader = DataLoader(
        Wav2VecDataset(
            train_df
        ),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        collate_fn=collate_wav2vec,
        num_workers=0,
        pin_memory=True
    )


    val_loader = DataLoader(
        Wav2VecDataset(
            val_df_fixed
        ),
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_wav2vec,
        num_workers=0,
        pin_memory=True
    )


    test_loader = DataLoader(
        Wav2VecDataset(
            test_df_fixed
        ),
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_wav2vec,
        num_workers=0,
        pin_memory=True
    )


    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    model = (
        Wav2Vec2ForSequenceClassification
        .from_pretrained(
            MODEL_NAME,
            num_labels=NUM_LABELS,
            label2id=label2id,
            id2label=id2label,
            ignore_mismatched_sizes=True
        )
    )

    model = model.to(
        DEVICE
    )


    # --------------------------------------------------------
    # OPTIMIZER
    # --------------------------------------------------------

    optimizer = (
        torch.optim.AdamW(
            model.parameters(),
            lr=LEARNING_RATE,
            weight_decay=
                WEIGHT_DECAY
        )
    )


    # --------------------------------------------------------
    # SCHEDULER
    # --------------------------------------------------------

    optimizer_steps_per_epoch = (
        math.ceil(
            len(train_loader)
            / GRAD_ACCUM
        )
    )

    total_training_steps = (
        optimizer_steps_per_epoch
        * MAX_EPOCHS
    )

    warmup_steps = int(
        total_training_steps
        * WARMUP_RATIO
    )


    scheduler = (
        get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=
                warmup_steps,
            num_training_steps=
                total_training_steps
        )
    )


    # --------------------------------------------------------
    # AMP
    # --------------------------------------------------------

    scaler = (
        torch.amp.GradScaler(
            "cuda"
        )
    )


    # --------------------------------------------------------
    # CHECKPOINT
    # --------------------------------------------------------

    checkpoint_path = (
        f"./workspace/"
        f"best_wav2vec2_"
        f"{train_size}_"
        f"seed{seed}.pt"
    )


    best_val_f1 = -1.0

    best_epoch = -1

    patience_counter = 0

    history = []

    start_time = time.time()


    # ========================================================
    # TRAINING LOOP
    # ========================================================

    for epoch in range(
        1,
        MAX_EPOCHS + 1
    ):

        model.train()

        optimizer.zero_grad(
            set_to_none=True
        )

        running_loss = 0.0
        total_samples = 0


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

                outputs = model(
                    input_values=
                        input_values,
                    labels=
                        labels
                )

                original_loss = (
                    outputs.loss
                )

                loss = (
                    original_loss
                    / GRAD_ACCUM
                )


            scaler.scale(
                loss
            ).backward()


            batch_size_now = (
                labels.size(0)
            )

            running_loss += (
                original_loss.item()
                * batch_size_now
            )

            total_samples += (
                batch_size_now
            )


            # ------------------------------------------------
            # OPTIMIZER STEP
            # ------------------------------------------------

            if (
                step % GRAD_ACCUM
                == 0
                or
                step
                == len(train_loader)
            ):

                scaler.unscale_(
                    optimizer
                )


                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    GRAD_CLIP
                )


                old_scale = (
                    scaler.get_scale()
                )


                scaler.step(
                    optimizer
                )


                scaler.update()


                new_scale = (
                    scaler.get_scale()
                )


                # If AMP overflow occurred,
                # optimizer step was skipped.
                optimizer_was_skipped = (
                    new_scale
                    < old_scale
                )


                optimizer.zero_grad(
                    set_to_none=True
                )


                # Advance scheduler only
                # if optimizer actually stepped.
                if not optimizer_was_skipped:

                    scheduler.step()


        epoch_loss = (
            running_loss
            / total_samples
        )


        # ====================================================
        # VALIDATION
        # ====================================================

        (
            val_metrics,
            _,
            _,
            _
        ) = evaluate_model(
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
                epoch_loss,

            "val_macro_f1":
                val_f1,

            "val_accuracy":
                val_metrics[
                    "accuracy"
                ],

            "val_balanced_accuracy":
                val_metrics[
                    "balanced_accuracy"
                ]
        })


        print(
            f"Epoch {epoch:02d} | "
            f"Loss={epoch_loss:.4f} | "
            f"Val Macro-F1="
            f"{val_f1:.4f}"
        )


        # ====================================================
        # BEST MODEL USING VALIDATION MACRO-F1 ONLY
        # ====================================================

        if val_f1 > best_val_f1:

            best_val_f1 = val_f1

            best_epoch = epoch

            patience_counter = 0


            torch.save(
                model.state_dict(),
                checkpoint_path
            )


        else:

            patience_counter += 1


        # ====================================================
        # EARLY STOPPING
        # ====================================================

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
    # RESTORE BEST VALIDATION CHECKPOINT
    # ========================================================

    model.load_state_dict(
        torch.load(
            checkpoint_path,
            map_location=DEVICE,
            weights_only=True
        )
    )


    # ========================================================
    # FINAL VALIDATION OUTPUT
    # SAVE FOR FUTURE FUSION
    # ========================================================

    (
        final_val_metrics,
        val_true,
        val_pred,
        val_prob
    ) = evaluate_model(
        model,
        val_loader
    )


    # ========================================================
    # TEST ONCE
    # ========================================================

    (
        test_metrics,
        test_true,
        test_pred,
        test_prob
    ) = evaluate_model(
        model,
        test_loader
    )


    # ========================================================
    # RESULT
    # ========================================================

    result = {

        "model":
            "Wav2Vec2",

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
    # SAVE OUTPUTS
    # ========================================================

    prefix = os.path.join(
        RESULTS_DIR,
        f"size{train_size}_seed{seed}"
    )


    # Validation
    np.save(
        prefix
        + "_val_true.npy",
        val_true
    )

    np.save(
        prefix
        + "_val_pred.npy",
        val_pred
    )

    np.save(
        prefix
        + "_val_prob.npy",
        val_prob
    )


    # Test
    np.save(
        prefix
        + "_test_true.npy",
        test_true
    )

    np.save(
        prefix
        + "_test_pred.npy",
        test_pred
    )

    np.save(
        prefix
        + "_test_prob.npy",
        test_prob
    )


    # Training history
    pd.DataFrame(
        history
    ).to_csv(
        prefix
        + "_history.csv",
        index=False
    )


    # Save model for full-data runs
    if train_size == 5402:

        torch.save(
            model.state_dict(),
            prefix
            + "_model.pt"
        )


    # ========================================================
    # PRINT TEST RESULTS
    # ========================================================

    print(
        "\nTEST RESULTS"
    )

    print(
        "Accuracy:",
        round(
            result[
                "accuracy"
            ],
            4
        )
    )

    print(
        "Macro-F1:",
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
        "Macro Precision:",
        round(
            result[
                "macro_precision"
            ],
            4
        )
    )

    print(
        "Macro Recall:",
        round(
            result[
                "macro_recall"
            ],
            4
        )
    )

    print(
        "Best Epoch:",
        best_epoch
    )

    print(
        "Best Val Macro-F1:",
        round(
            best_val_f1,
            4
        )
    )

    print(
        "Training Time:",
        round(
            training_time,
            1
        ),
        "sec"
    )


    # ========================================================
    # CLEAN TEMP CHECKPOINT
    # ========================================================

    if os.path.exists(
        checkpoint_path
    ):

        os.remove(
            checkpoint_path
        )


    # ========================================================
    # GPU CLEANUP
    # ========================================================

    del model
    del optimizer
    del scheduler
    del scaler

    gc.collect()

    torch.cuda.empty_cache()


    return result


# ============================================================
# 14. FINAL STATUS
# ============================================================

print("\n" + "=" * 70)

print("✅ WAV2VEC2 PIPELINE READY")

print("=" * 70)

print("Model:", MODEL_NAME)

print(
    "Batch size:",
    BATCH_SIZE
)

print(
    "Gradient accumulation:",
    GRAD_ACCUM
)

print(
    "Effective batch:",
    EFFECTIVE_BATCH_SIZE
)

print(
    "Learning rate:",
    LEARNING_RATE
)

print(
    "Max epochs:",
    MAX_EPOCHS
)

print(
    "Patience:",
    PATIENCE
)

print(
    "Checkpoint criterion:"
    " Validation Macro-F1"
)

print(
    "Test protocol:"
    " evaluate once after restoring"
    " best validation checkpoint"
)

print(
    "\nNEXT RUNS:"
)

print(
    "3000 × seeds 42, 123, 2026"
)

print(
    "4000 × seeds 42, 123, 2026"
)

print(
    "5402 × seeds 42, 123, 2026"
)