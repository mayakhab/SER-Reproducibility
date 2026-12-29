
# ============================================================
# SER MAJOR REVISION — WAV2VEC2 TRAINING
# SEEDS: 123 and 2026
#
# Training: CREMA-D + RAVDESS (5402)
# Validation: CREMA-D + RAVDESS (1406)
# Original Test: 1690 (NOT used during training)
# External MELD Test: NOT used during training
#
# Checkpoints saved independently on Google Drive
# Same protocol as successful Seed 42
# ============================================================

import os
import gc
import json
import math
import time
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    f1_score,
    accuracy_score
)

from transformers import (
    Wav2Vec2ForSequenceClassification,
    get_linear_schedule_with_warmup
)

pass  # Historical Colab mount omitted.


# ============================================================
# 1. GOOGLE DRIVE
# ============================================================

MOUNT = "./workspace"

if not os.path.ismount(MOUNT):
    pass  # Historical Colab mount omitted.

BASE = (
    Path(MOUNT) / "revision"
)

RESULTS_ROOT = (
    BASE / "wav2vec2_new_retraining"
)

RESULTS_ROOT.mkdir(
    parents=True,
    exist_ok=True
)

assert torch.cuda.is_available(), (
    "GPU not available. Enable Tesla T4 in Colab."
)

DEVICE = torch.device("cuda")

print("=" * 65)
print("WAV2VEC2 — MULTI-SEED TRAINING")
print("=" * 65)

print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__)


# ============================================================
# 2. CONFIGURATION
# ============================================================

SEEDS = [123, 2026]

MODEL_ID = "facebook/wav2vec2-base"

BATCH_SIZE = 2

GRADIENT_ACCUMULATION = 8

EFFECTIVE_BATCH_SIZE = (
    BATCH_SIZE * GRADIENT_ACCUMULATION
)

MAX_EPOCHS = 10
EARLY_STOPPING_PATIENCE = 2

LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01

EMOTIONS = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad"
]

LABEL2ID = {
    emotion: i
    for i, emotion in enumerate(EMOTIONS)
}

ID2LABEL = {
    i: emotion
    for emotion, i in LABEL2ID.items()
}


# ============================================================
# 3. ORIGINAL TRAIN / VALIDATION / TEST SPLITS
# ============================================================

TRAIN_PATH = (
    BASE
    / "training_indices"
    / "train_indices.csv"
)

VAL_PATH = (
    BASE
    / "training_indices"
    / "validation_indices.csv"
)

TEST_PATH = (
    BASE
    / "training_indices"
    / "test_indices.csv"
)

WAVE_PATH = (
    BASE
    / "preprocessed"
    / "ser_waveforms_64000.npy"
)

CACHE_INDEX_PATH = (
    BASE
    / "preprocessed"
    / "ser_cache_index.csv"
)

for path in [
    TRAIN_PATH,
    VAL_PATH,
    TEST_PATH,
    WAVE_PATH,
    CACHE_INDEX_PATH
]:
    assert path.is_file(), (
        f"Missing required file: {path}"
    )

train_df = pd.read_csv(TRAIN_PATH)
val_df = pd.read_csv(VAL_PATH)
test_df = pd.read_csv(TEST_PATH)

cache_index = pd.read_csv(
    CACHE_INDEX_PATH
)

WAVES = np.load(
    WAVE_PATH,
    mmap_mode="r"
)

assert WAVES.shape == (8498, 64000)

assert len(train_df) == 5402
assert len(val_df) == 1406
assert len(test_df) == 1690

assert len(cache_index) == 8498

assert np.array_equal(
    cache_index["cache_index"].to_numpy(),
    np.arange(8498)
)

# Validate mapping and alignment.
for split_name, frame in [
    ("train", train_df),
    ("validation", val_df),
    ("test", test_df)
]:

    indices = frame[
        "cache_index"
    ].to_numpy(dtype=np.int64)

    assert np.all(
        (indices >= 0) &
        (indices < 8498)
    )

    expected_labels = (
        frame["emotion"]
        .map(LABEL2ID)
        .to_numpy()
    )

    assert np.array_equal(
        frame["label_id"].to_numpy(),
        expected_labels
    ), f"{split_name}: label mapping mismatch"

    cached_emotions = (
        cache_index.iloc[indices][
            "emotion"
        ].to_numpy()
    )

    assert np.array_equal(
        cached_emotions,
        frame["emotion"].to_numpy()
    ), f"{split_name}: cache alignment mismatch"

# Check partitions are disjoint.
train_ids = set(train_df["cache_index"])
val_ids = set(val_df["cache_index"])
test_ids = set(test_df["cache_index"])

assert train_ids.isdisjoint(val_ids)
assert train_ids.isdisjoint(test_ids)
assert val_ids.isdisjoint(test_ids)

print("\nDATA VERIFIED")
print("Train:", len(train_df))
print("Validation:", len(val_df))
print("Original Test (held out):", len(test_df))
print("Waveform cache:", WAVES.shape)
print("Effective batch size:", EFFECTIVE_BATCH_SIZE)


# ============================================================
# 4. DATASET
# ============================================================

class SERWaveDataset(Dataset):

    def __init__(self, frame):

        self.indices = frame[
            "cache_index"
        ].to_numpy(dtype=np.int64)

        self.labels = frame[
            "label_id"
        ].to_numpy(dtype=np.int64)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):

        waveform = np.array(
            WAVES[self.indices[index]],
            dtype=np.float32,
            copy=True
        )

        # Same waveform normalization as Seed 42.
        waveform = (
            waveform - waveform.mean()
        ) / (
            waveform.std() + 1e-7
        )

        return (
            torch.from_numpy(waveform),
            torch.tensor(
                int(self.labels[index]),
                dtype=torch.long
            )
        )


train_dataset = SERWaveDataset(train_df)
val_dataset = SERWaveDataset(val_df)


# ============================================================
# 5. METRICS
# ============================================================

@torch.inference_mode()
def evaluate_validation(model, loader):

    model.eval()

    all_logits = []
    all_labels = []

    for audio, labels in loader:

        audio = audio.to(
            DEVICE,
            non_blocking=True
        )

        with torch.autocast(
            "cuda",
            dtype=torch.float16
        ):

            logits = model(
                input_values=audio
            ).logits

        all_logits.append(
            logits.float().cpu().numpy()
        )

        all_labels.append(
            labels.numpy()
        )

    logits = np.concatenate(
        all_logits,
        axis=0
    )

    labels = np.concatenate(
        all_labels,
        axis=0
    )

    predictions = logits.argmax(axis=1)

    macro_f1 = f1_score(
        labels,
        predictions,
        labels=list(range(6)),
        average="macro",
        zero_division=0
    )

    accuracy = accuracy_score(
        labels,
        predictions
    )

    return {
        "macro_f1": float(macro_f1),
        "accuracy": float(accuracy)
    }


# ============================================================
# 6. TRAIN ONE SEED
# ============================================================

def train_one_seed(seed):

    print("\n" + "=" * 70)
    print(f"STARTING WAV2VEC2 TRAINING — SEED {seed}")
    print("=" * 70)

    OUT = (
        RESULTS_ROOT
        / f"seed{seed}"
    )

    BEST_DIR = OUT / "best_model"

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    # Do not overwrite completed training.
    result_file = OUT / "result.json"

    if (
        result_file.is_file()
        and (BEST_DIR / "config.json").is_file()
        and list(BEST_DIR.glob("*.safetensors"))
    ):

        saved_result = json.loads(
            result_file.read_text(
                encoding="utf-8"
            )
        )

        if (
            saved_result.get("seed") == seed
            and saved_result.get(
                "encoder_gradient_check"
            ) is True
        ):

            print(
                f"Seed {seed} already completed. "
                "Skipping to prevent overwriting."
            )

            print(
                "Best Validation Macro-F1:",
                saved_result.get(
                    "best_validation_macro_f1"
                )
            )

            return saved_result

        raise RuntimeError(
            f"Existing checkpoint for seed {seed} "
            "needs manual verification before reuse."
        )

    # --------------------------------------------------------
    # 6A. REPRODUCIBILITY
    # --------------------------------------------------------

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        num_workers=0,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    gc.collect()
    torch.cuda.empty_cache()

    # --------------------------------------------------------
    # 6B. MODEL
    # --------------------------------------------------------

    model = (
        Wav2Vec2ForSequenceClassification
        .from_pretrained(
            MODEL_ID,
            num_labels=6,
            label2id=LABEL2ID,
            id2label=ID2LABEL,
            ignore_mismatched_sizes=True
        )
    )

    model.freeze_feature_encoder()

    # Critical: keep gradient checkpointing disabled.
    model.gradient_checkpointing_disable()

    model.to(DEVICE)

    trainable_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(
        "Trainable parameters:",
        trainable_parameters
    )

    optimizer = torch.optim.AdamW(
        [
            p for p in model.parameters()
            if p.requires_grad
        ],
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    steps_per_epoch = math.ceil(
        len(train_loader)
        / GRADIENT_ACCUMULATION
    )

    total_steps = (
        steps_per_epoch * MAX_EPOCHS
    )

    scheduler = (
        get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=max(
                1,
                int(0.1 * total_steps)
            ),
            num_training_steps=total_steps
        )
    )

    scaler = torch.amp.GradScaler("cuda")

    config = {
        "model": MODEL_ID,
        "seed": seed,
        "train_samples": len(train_df),
        "validation_samples": len(val_df),
        "held_out_test_samples": len(test_df),
        "sampling_rate": 16000,
        "waveform_samples": 64000,
        "batch_size": BATCH_SIZE,
        "gradient_accumulation": GRADIENT_ACCUMULATION,
        "effective_batch_size": EFFECTIVE_BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "feature_encoder_frozen": True,
        "gradient_checkpointing": False,
        "selection_metric": "validation_macro_f1",
        "label2id": LABEL2ID,
        "torch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "external_dataset": "MELD",
        "external_dataset_used_in_training": False
    }

    (OUT / "training_config.json").write_text(
        json.dumps(
            config,
            indent=2
        ),
        encoding="utf-8"
    )

    # --------------------------------------------------------
    # 6C. TRAINING
    # --------------------------------------------------------

    best_f1 = -1.0
    best_epoch = None

    no_improvement = 0
    gradient_checked = False

    history = []

    for epoch in range(
        1,
        MAX_EPOCHS + 1
    ):

        epoch_start = time.time()

        model.train()
        optimizer.zero_grad(set_to_none=True)

        loss_sum = 0.0
        n_batches = len(train_loader)

        for step, (audio, labels) in enumerate(
            train_loader
        ):

            audio = audio.to(
                DEVICE,
                non_blocking=True
            )

            labels = labels.to(
                DEVICE,
                non_blocking=True
            )

            with torch.autocast(
                "cuda",
                dtype=torch.float16
            ):

                output = model(
                    input_values=audio,
                    labels=labels
                )

                loss = output.loss

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite loss | "
                    f"Seed={seed}, "
                    f"Epoch={epoch}, "
                    f"Step={step}"
                )

            group_start = (
                step // GRADIENT_ACCUMULATION
            ) * GRADIENT_ACCUMULATION

            group_size = min(
                GRADIENT_ACCUMULATION,
                n_batches - group_start
            )

            scaler.scale(
                loss / group_size
            ).backward()

            # Verify gradients in transformer encoder.
            if not gradient_checked:

                encoder_grad = (
                    model.wav2vec2
                    .encoder
                    .layers[-1]
                    .feed_forward
                    .output_dense
                    .weight.grad
                )

                assert encoder_grad is not None, (
                    "Transformer encoder gradients missing."
                )

                assert torch.isfinite(
                    encoder_grad
                ).all(), (
                    "Non-finite Transformer gradients."
                )

                assert (
                    encoder_grad.abs().sum().item() > 0
                ), (
                    "Transformer encoder gradient is zero."
                )

                gradient_checked = True

                print(
                    "ENCODER GRADIENT CHECK: PASSED",
                    flush=True
                )

            loss_sum += float(
                loss.detach().cpu()
            )

            update_now = (
                (step + 1) % GRADIENT_ACCUMULATION == 0
                or (step + 1) == n_batches
            )

            if update_now:

                scaler.unscale_(optimizer)

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0
                )

                old_scale = scaler.get_scale()

                scaler.step(optimizer)
                scaler.update()

                # Scheduler only advances if optimizer step ran.
                if scaler.get_scale() >= old_scale:
                    scheduler.step()

                optimizer.zero_grad(
                    set_to_none=True
                )

            if (step + 1) % 400 == 0:

                print(
                    f"Seed {seed} | "
                    f"Epoch {epoch} | "
                    f"Batch {step+1}/{n_batches} | "
                    f"Loss={loss.item():.4f}",
                    flush=True
                )

        # ----------------------------------------------------
        # 6D. VALIDATION
        # ----------------------------------------------------

        validation = evaluate_validation(
            model,
            val_loader
        )

        record = {
            "seed": seed,
            "epoch": epoch,
            "train_loss": (
                loss_sum / n_batches
            ),
            "val_macro_f1": (
                validation["macro_f1"]
            ),
            "val_accuracy": (
                validation["accuracy"]
            ),
            "epoch_seconds": round(
                time.time() - epoch_start,
                2
            )
        }

        history.append(record)

        pd.DataFrame(history).to_csv(
            OUT / "training_history.csv",
            index=False
        )

        print(
            "\n"
            f"SEED {seed} | "
            f"EPOCH {epoch}/{MAX_EPOCHS} | "
            f"Loss={record['train_loss']:.4f} | "
            f"Val Macro-F1={record['val_macro_f1']:.4f} | "
            f"Val Accuracy={record['val_accuracy']:.4f}",
            flush=True
        )

        # ----------------------------------------------------
        # 6E. BEST CHECKPOINT
        # ----------------------------------------------------

        if (
            validation["macro_f1"]
            > best_f1 + 1e-5
        ):

            best_f1 = validation["macro_f1"]
            best_epoch = epoch

            no_improvement = 0

            model.save_pretrained(
                BEST_DIR,
                safe_serialization=True
            )

            print(
                f"BEST CHECKPOINT SAVED | "
                f"Seed={seed} | "
                f"Epoch={epoch} | "
                f"Val Macro-F1={best_f1:.4f}",
                flush=True
            )

        else:

            no_improvement += 1

            if (
                no_improvement
                >= EARLY_STOPPING_PATIENCE
            ):

                print(
                    f"EARLY STOPPING | "
                    f"Seed={seed}",
                    flush=True
                )

                break

    # --------------------------------------------------------
    # 6F. FINAL SAVE
    # --------------------------------------------------------

    assert (
        BEST_DIR / "config.json"
    ).is_file()

    assert list(
        BEST_DIR.glob("*.safetensors")
    )

    summary = {
        "model": MODEL_ID,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_f1,
        "epochs_completed": len(history),
        "encoder_gradient_check": gradient_checked,
        "checkpoint": str(BEST_DIR),
        "status": "TRAINING_COMPLETED"
    }

    result_file.write_text(
        json.dumps(
            summary,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 70)
    print(
        f"WAV2VEC2 SEED {seed} TRAINING COMPLETED"
    )
    print("=" * 70)

    print("Best epoch:", best_epoch)
    print(
        "Best Validation Macro-F1:",
        round(best_f1, 4)
    )
    print(
        "Gradient verification:",
        gradient_checked
    )
    print("Saved checkpoint:", BEST_DIR)

    del model
    del optimizer
    del scheduler
    del scaler

    gc.collect()
    torch.cuda.empty_cache()

    return summary


# ============================================================
# 7. RUN SEED 123 AND 2026 AUTOMATICALLY
# ============================================================

all_results = []

for seed in SEEDS:

    result = train_one_seed(seed)

    all_results.append(result)

    gc.collect()
    torch.cuda.empty_cache()


# ============================================================
# 8. FINAL MULTI-SEED SUMMARY
# ============================================================

summary_df = pd.DataFrame(
    all_results
)

summary_path = (
    RESULTS_ROOT
    / "wav2vec2_seeds_123_2026_training_summary.csv"
)

summary_df.to_csv(
    summary_path,
    index=False
)

print("\n" + "=" * 75)
print("WAV2VEC2 — BOTH NEW SEEDS COMPLETED")
print("=" * 75)

print(
    summary_df[
        [
            "seed",
            "best_epoch",
            "best_validation_macro_f1",
            "epochs_completed",
            "encoder_gradient_check"
        ]
    ].to_string(index=False)
)

print("\nSaved:", summary_path)
print("MULTI-SEED WAV2VEC2 TRAINING COMPLETED")
