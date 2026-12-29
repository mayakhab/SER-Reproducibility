
# ============================================================
# SER REVISION — WAV2VEC2 FULL FINE-TUNING
# SEED 42 — VERIFIED GRADIENT FLOW
# CREMA-D + RAVDESS
# MELD NOT USED FOR TRAINING OR VALIDATION
# ============================================================

import os, gc, json, random, math, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score, accuracy_score
from transformers import (
    Wav2Vec2ForSequenceClassification,
    get_linear_schedule_with_warmup
)
pass  # Historical Colab mount omitted.

# ---------- DRIVE ----------
MOUNT = "./workspace"
if not os.path.ismount(MOUNT):
    pass  # Historical Colab mount omitted.

BASE = Path(MOUNT) / "revision"
OUT = BASE / "wav2vec2_new_retraining" / "seed42"
BEST_DIR = OUT / "best_model"
OUT.mkdir(parents=True, exist_ok=True)

assert torch.cuda.is_available(), "Enable GPU in Colab."
DEVICE = torch.device("cuda")

# ---------- CONFIG ----------
SEED = 42
MODEL_ID = "facebook/wav2vec2-base"

BATCH_SIZE = 2
ACCUMULATION = 8
MAX_EPOCHS = 10
PATIENCE = 2
LR = 2e-5
WEIGHT_DECAY = 0.01

EMOTIONS = [
    "angry", "disgust", "fear",
    "happy", "neutral", "sad"
]

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# ---------- ORIGINAL DATA ----------
train_df = pd.read_csv(
    BASE / "training_indices/train_indices.csv"
)
val_df = pd.read_csv(
    BASE / "training_indices/validation_indices.csv"
)
test_df = pd.read_csv(
    BASE / "training_indices/test_indices.csv"
)

WAVES = np.load(
    BASE / "preprocessed/ser_waveforms_64000.npy",
    mmap_mode="r"
)

original_index = pd.read_csv(
    BASE / "preprocessed/ser_cache_index.csv"
)

assert WAVES.shape == (8498, 64000)
assert len(train_df) == 5402
assert len(val_df) == 1406
assert len(test_df) == 1690

LABEL_MAP = {
    name: i for i, name in enumerate(EMOTIONS)
}

for name, frame in [
    ("train", train_df),
    ("validation", val_df),
    ("test", test_df)
]:
    ids = frame["cache_index"].to_numpy(dtype=int)

    assert np.all((ids >= 0) & (ids < len(WAVES)))

    assert np.array_equal(
        frame["label_id"].to_numpy(dtype=int),
        frame["emotion"].map(LABEL_MAP).to_numpy(dtype=int)
    ), f"{name}: incorrect label mapping"

    assert np.array_equal(
        frame["emotion"].to_numpy(),
        original_index.iloc[ids]["emotion"].to_numpy()
    ), f"{name}: cache alignment error"

class WaveDataset(Dataset):
    def __init__(self, frame):
        self.indices = frame[
            "cache_index"
        ].to_numpy(dtype=int)

        self.labels = frame[
            "label_id"
        ].to_numpy(dtype=int)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        audio = np.array(
            WAVES[self.indices[index]],
            dtype=np.float32,
            copy=True
        )

        audio = (
            (audio - audio.mean()) /
            (audio.std() + 1e-7)
        )

        return (
            torch.from_numpy(audio),
            torch.tensor(
                int(self.labels[index]),
                dtype=torch.long
            )
        )

train_loader = DataLoader(
    WaveDataset(train_df),
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=True
)

val_loader = DataLoader(
    WaveDataset(val_df),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=True
)

# ---------- MODEL ----------
gc.collect()
torch.cuda.empty_cache()

model = Wav2Vec2ForSequenceClassification.from_pretrained(
    MODEL_ID,
    num_labels=6,
    label2id=LABEL_MAP,
    id2label={i: n for n, i in LABEL_MAP.items()},
    ignore_mismatched_sizes=True
)

model.freeze_feature_encoder()

# Critical fix for the checkpointing/gradients warning.
model.gradient_checkpointing_disable()

model.to(DEVICE)

optimizer = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad],
    lr=LR,
    weight_decay=WEIGHT_DECAY
)

steps_per_epoch = math.ceil(
    len(train_loader) / ACCUMULATION
)

scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=max(
        1,
        int(0.1 * steps_per_epoch * MAX_EPOCHS)
    ),
    num_training_steps=steps_per_epoch * MAX_EPOCHS
)

scaler = torch.amp.GradScaler("cuda")

# ---------- VALIDATION ----------
@torch.inference_mode()
def evaluate_validation():
    model.eval()
    all_logits = []
    all_labels = []

    for audio, labels in val_loader:
        audio = audio.to(DEVICE, non_blocking=True)

        with torch.autocast(
            "cuda", dtype=torch.float16
        ):
            logits = model(
                input_values=audio
            ).logits

        all_logits.append(
            logits.float().cpu().numpy()
        )
        all_labels.append(labels.numpy())

    logits = np.concatenate(all_logits)
    labels = np.concatenate(all_labels)

    predictions = logits.argmax(axis=1)

    return {
        "macro_f1": float(f1_score(
            labels,
            predictions,
            labels=list(range(6)),
            average="macro",
            zero_division=0
        )),
        "accuracy": float(
            accuracy_score(labels, predictions)
        )
    }

# ---------- SAVE CONFIG ----------
config = {
    "model": MODEL_ID,
    "seed": SEED,
    "training_samples": len(train_df),
    "validation_samples": len(val_df),
    "held_out_test_samples": len(test_df),
    "sampling_rate": 16000,
    "audio_samples": 64000,
    "batch_size": BATCH_SIZE,
    "gradient_accumulation": ACCUMULATION,
    "effective_batch_size": BATCH_SIZE * ACCUMULATION,
    "max_epochs": MAX_EPOCHS,
    "early_stopping_patience": PATIENCE,
    "learning_rate": LR,
    "weight_decay": WEIGHT_DECAY,
    "feature_encoder_frozen": True,
    "gradient_checkpointing": False,
    "validation_metric": "macro_f1",
    "label2id": LABEL_MAP,
    "torch": torch.__version__,
    "gpu": torch.cuda.get_device_name(0),
    "external_test": "MELD — excluded from training"
}

(OUT / "training_config.json").write_text(
    json.dumps(config, indent=2),
    encoding="utf-8"
)

print("=" * 65)
print("WAV2VEC2 TRAINING — SEED 42")
print("=" * 65)
print("GPU:", torch.cuda.get_device_name(0))
print("Train samples:", len(train_df))
print("Validation samples:", len(val_df))
print("Effective batch size:", BATCH_SIZE * ACCUMULATION)
print("Gradient checkpointing: DISABLED")
print("Output:", OUT)

# ---------- TRAIN ----------
history = []
best_f1 = -1.0
best_epoch = None
no_improvement = 0
gradient_checked = False

for epoch in range(1, MAX_EPOCHS + 1):

    start = time.time()

    model.train()
    optimizer.zero_grad(set_to_none=True)

    loss_sum = 0.0
    n_batches = len(train_loader)

    for step, (audio, labels) in enumerate(train_loader):

        audio = audio.to(
            DEVICE, non_blocking=True
        )
        labels = labels.to(
            DEVICE, non_blocking=True
        )

        with torch.autocast(
            "cuda", dtype=torch.float16
        ):
            output = model(
                input_values=audio,
                labels=labels
            )
            loss = output.loss

        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Non-finite training loss: "
                f"epoch={epoch}, step={step}"
            )

        group_start = (
            step // ACCUMULATION
        ) * ACCUMULATION

        group_size = min(
            ACCUMULATION,
            n_batches - group_start
        )

        scaler.scale(
            loss / group_size
        ).backward()

        # Verify actual gradients in the Transformer encoder.
        if not gradient_checked:
            encoder_grad = (
                model.wav2vec2.encoder.layers[-1]
                .feed_forward.output_dense.weight.grad
            )

            assert encoder_grad is not None, (
                "Transformer encoder is not receiving gradients."
            )

            assert torch.isfinite(encoder_grad).all(), (
                "Invalid Transformer gradients."
            )

            assert encoder_grad.abs().sum().item() > 0, (
                "Transformer gradients are all zero."
            )

            gradient_checked = True

            print(
                "ENCODER GRADIENT CHECK: PASSED",
                flush=True
            )

        loss_sum += loss.item()

        update_now = (
            (step + 1) % ACCUMULATION == 0
            or (step + 1) == n_batches
        )

        if update_now:
            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )

            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()

            # Advance LR only if the optimizer step ran.
            if scaler.get_scale() >= old_scale:
                scheduler.step()

            optimizer.zero_grad(set_to_none=True)

        if (step + 1) % 400 == 0:
            print(
                f"Epoch {epoch} | "
                f"Batch {step+1}/{n_batches} | "
                f"Loss={loss.item():.4f}",
                flush=True
            )

    validation = evaluate_validation()

    record = {
        "epoch": epoch,
        "train_loss": loss_sum / n_batches,
        "val_macro_f1": validation["macro_f1"],
        "val_accuracy": validation["accuracy"],
        "epoch_seconds": round(time.time() - start, 2)
    }

    history.append(record)

    pd.DataFrame(history).to_csv(
        OUT / "training_history.csv",
        index=False
    )

    print(
        f"\nEPOCH {epoch}/{MAX_EPOCHS} | "
        f"Loss={record['train_loss']:.4f} | "
        f"Val Macro-F1={record['val_macro_f1']:.4f} | "
        f"Val Accuracy={record['val_accuracy']:.4f}",
        flush=True
    )

    if validation["macro_f1"] > best_f1 + 1e-5:
        best_f1 = validation["macro_f1"]
        best_epoch = epoch
        no_improvement = 0

        model.save_pretrained(
            BEST_DIR,
            safe_serialization=True
        )

        print(
            "BEST CHECKPOINT SAVED",
            flush=True
        )

    else:
        no_improvement += 1

        if no_improvement >= PATIENCE:
            print("EARLY STOPPING")
            break

summary = {
    "model": MODEL_ID,
    "seed": SEED,
    "best_epoch": best_epoch,
    "best_validation_macro_f1": best_f1,
    "epochs_completed": len(history),
    "encoder_gradient_check": gradient_checked,
    "checkpoint": str(BEST_DIR)
}

(OUT / "result.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

assert list(BEST_DIR.glob("*.safetensors")), (
    "Best model checkpoint was not saved."
)

print("\n" + "=" * 65)
print("WAV2VEC2 SEED 42 TRAINING COMPLETED")
print("=" * 65)
print("Best epoch:", best_epoch)
print("Best Validation Macro-F1:", round(best_f1, 4))
print("Gradient verification:", gradient_checked)
print("Checkpoint:", BEST_DIR)
