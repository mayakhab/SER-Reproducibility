
# ============================================================
# WAV2VEC2 NEW CHECKPOINTS — TEMPERATURE SCALING
# Seeds: 42, 123, 2026
# Fit T on VALIDATION only; evaluate on Original Test and MELD
# ============================================================

import os
import gc
import json
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score
)
from transformers import Wav2Vec2ForSequenceClassification

# ---------- 1. Locate project files ----------
BASE_CANDIDATES = [
    Path("./workspace/revision"),
]

BASE = next(
    (p for p in BASE_CANDIDATES
     if (p / "wav2vec2_new_retraining").exists()),
    None
)
if BASE is None:
    raise FileNotFoundError(
        "Could not find wav2vec2_new_retraining. "
        "Check that the local workspace is configured."
    )

def find_existing(candidates, description):
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        f"Could not find {description}. Checked:\n" +
        "\n".join(str(p) for p in candidates)
    )

WAVE_PATH = find_existing([
    BASE / "preprocessed" / "ser_waveforms_64000.npy",
    Path("./workspace/revision/preprocessed/ser_waveforms_64000.npy"),
], "ser_waveforms_64000.npy")

VAL_PATH = find_existing([
    BASE / "training_indices" / "validation_indices.csv",
    Path("./workspace/revision/training_indices/validation_indices.csv"),
], "validation_indices.csv")

SEEDS = [42, 123, 2026]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LABELS = ["angry", "disgust", "fear", "happy", "neutral", "sad"]

print("Project:", BASE)
print("Waveform cache:", WAVE_PATH)
print("Validation indices:", VAL_PATH)
print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

# ---------- 2. Load validation data ----------
WAVES = np.load(WAVE_PATH, mmap_mode="r")
val_df = pd.read_csv(VAL_PATH)

required_cols = {"cache_index", "label_id"}
if not required_cols.issubset(val_df.columns):
    raise ValueError(f"Validation CSV needs columns: {required_cols}")

val_indices = val_df["cache_index"].to_numpy(dtype=np.int64)
val_y_from_csv = val_df["label_id"].to_numpy(dtype=np.int64)

assert WAVES.shape == (8498, 64000), f"Unexpected waveform shape: {WAVES.shape}"
assert len(val_indices) == 1406, f"Expected 1406 validation samples, got {len(val_indices)}"
assert np.all((val_y_from_csv >= 0) & (val_y_from_csv < 6))

# ---------- 3. Inference helper: same per-utterance normalization ----------
def get_logits(model, indices, batch_size=4):
    all_logits = []

    for start in range(0, len(indices), batch_size):
        batch_indices = indices[start:start + batch_size]

        x = np.stack([
            np.asarray(WAVES[int(i)], dtype=np.float32)
            for i in batch_indices
        ])

        # Normalize each waveform independently, matching training
        x_mean = x.mean(axis=1, keepdims=True)
        x_std = x.std(axis=1, keepdims=True)
        x = (x - x_mean) / (x_std + 1e-7)

        input_values = torch.from_numpy(x).to(DEVICE)

        with torch.inference_mode():
            logits = model(input_values=input_values).logits

        all_logits.append(logits.float().cpu().numpy())

        if DEVICE.type == "cuda":
            del input_values, logits

    return np.concatenate(all_logits, axis=0).astype(np.float64)

# ---------- 4. Calibration and metrics ----------
def nll_from_logits(logits, y, temperature=1.0):
    scaled = logits / float(temperature)
    log_probs = scaled - logsumexp(scaled, axis=1, keepdims=True)
    return float(-log_probs[np.arange(len(y)), y].mean())

def ece_score(y, probs, n_bins=15):
    confidence = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct = (predictions == y).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0

    for b in range(n_bins):
        if b == n_bins - 1:
            mask = (confidence >= edges[b]) & (confidence <= edges[b + 1])
        else:
            mask = (confidence >= edges[b]) & (confidence < edges[b + 1])

        if np.any(mask):
            ece += mask.mean() * abs(
                correct[mask].mean() - confidence[mask].mean()
            )

    return float(ece)

def calculate_metrics(logits, y, temperature=1.0):
    probs = softmax(logits / float(temperature), axis=1)
    one_hot = np.eye(6, dtype=np.float64)[y]

    return {
        "NLL": nll_from_logits(logits, y, temperature),
        "Brier": float(np.mean(np.sum((probs - one_hot) ** 2, axis=1))),
        "ECE15": ece_score(y, probs, n_bins=15),
        "Accuracy": float(accuracy_score(y, probs.argmax(axis=1))),
        "Macro_F1": float(f1_score(
            y, probs.argmax(axis=1),
            labels=np.arange(6),
            average="macro",
            zero_division=0
        )),
        "Balanced_Accuracy": float(balanced_accuracy_score(
            y, probs.argmax(axis=1)
        )),
    }

# ---------- 5. Fit one temperature per seed using validation only ----------
rows = []
calibration_dir = BASE / "calibration_wav2vec2_new"
calibration_dir.mkdir(parents=True, exist_ok=True)

reference_test_y = None
reference_meld_y = None

for seed in SEEDS:
    print(f"\n{'=' * 65}")
    print(f"Processing Wav2Vec2 seed {seed}")
    print("=" * 65)

    seed_dir = BASE / "wav2vec2_new_retraining" / f"seed{seed}"
    ckpt_dir = seed_dir / "best_model"
    eval_dir = seed_dir / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)

    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_dir}")

    # Load held-out test/MELD logits saved by the previous evaluator
    original_logits_path = eval_dir / "original_test_logits.npy"
    original_labels_path = eval_dir / "original_test_labels.npy"
    meld_logits_path = eval_dir / "meld_test_logits.npy"
    meld_labels_path = eval_dir / "meld_test_labels.npy"

    for p in [original_logits_path, original_labels_path,
              meld_logits_path, meld_labels_path]:
        if not p.exists():
            raise FileNotFoundError(
                f"Missing evaluation file: {p}\n"
                "Run the previous Wav2Vec2 three-seed evaluator first."
            )

    original_logits = np.load(original_logits_path).astype(np.float64)
    original_y = np.load(original_labels_path).astype(np.int64)
    meld_logits = np.load(meld_logits_path).astype(np.float64)
    meld_y = np.load(meld_labels_path).astype(np.int64)

    # Verify test labels are identical across seeds
    if reference_test_y is None:
        reference_test_y = original_y.copy()
        reference_meld_y = meld_y.copy()
    else:
        assert np.array_equal(original_y, reference_test_y), \
            "Original test labels differ across seeds."
        assert np.array_equal(meld_y, reference_meld_y), \
            "MELD labels differ across seeds."

    assert original_logits.shape == (len(original_y), 6)
    assert meld_logits.shape == (len(meld_y), 6)

    # Use saved validation logits if both files exist.
    # Otherwise, recompute from this seed's best checkpoint.
    val_logits_path = eval_dir / "validation_logits.npy"
    val_labels_path = eval_dir / "validation_labels.npy"

    if val_logits_path.exists() and val_labels_path.exists():
        val_logits = np.load(val_logits_path).astype(np.float64)
        val_y = np.load(val_labels_path).astype(np.int64)

        if not np.array_equal(val_y, val_y_from_csv):
            raise ValueError(
                f"Validation labels/order mismatch for seed {seed}."
            )

        print("Using saved validation logits.")
    else:
        print("Computing validation logits from best checkpoint...")

        model = Wav2Vec2ForSequenceClassification.from_pretrained(
            str(ckpt_dir),
            local_files_only=True
        )
        model.to(DEVICE)
        model.eval()

        if model.config.num_labels != 6:
            raise ValueError(
                f"Expected 6 model outputs; got {model.config.num_labels}"
            )

        val_logits = get_logits(model, val_indices, batch_size=4)
        val_y = val_y_from_csv.copy()

        np.save(val_logits_path, val_logits)
        np.save(val_labels_path, val_y)

        del model
        gc.collect()
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    assert val_logits.shape == (len(val_y), 6)
    assert np.array_equal(val_y, val_y_from_csv)

    # Optimize log(T) to minimize validation NLL
    opt = minimize_scalar(
        lambda log_t: nll_from_logits(
            val_logits, val_y, temperature=np.exp(log_t)
        ),
        bounds=(np.log(0.05), np.log(10.0)),
        method="bounded",
        options={"xatol": 1e-5}
    )
    T = float(np.exp(opt.x))

    print(f"Selected temperature T = {T:.6f}")
    print(f"Validation NLL: {nll_from_logits(val_logits, val_y):.6f}"
          f" -> {nll_from_logits(val_logits, val_y, T):.6f}")

    # Evaluate uncalibrated and calibrated outputs
    for dataset_name, logits, y in [
        ("Original_Test", original_logits, original_y),
        ("MELD_Test", meld_logits, meld_y),
    ]:
        before = calculate_metrics(logits, y, temperature=1.0)
        after = calculate_metrics(logits, y, temperature=T)

        row = {
            "seed": seed,
            "dataset": dataset_name,
            "temperature_T": T,
        }

        for metric_name, value in before.items():
            row[f"{metric_name}_before"] = value
        for metric_name, value in after.items():
            row[f"{metric_name}_after"] = value

        rows.append(row)

        # Save calibrated probabilities for reproducibility
        calibrated_probs = softmax(logits / T, axis=1)
        np.save(
            eval_dir / f"{dataset_name.lower()}_probs_calibrated.npy",
            calibrated_probs
        )

        print(f"\n{dataset_name}")
        print(
            f"NLL:   {before['NLL']:.4f} -> {after['NLL']:.4f}\n"
            f"Brier: {before['Brier']:.4f} -> {after['Brier']:.4f}\n"
            f"ECE15: {before['ECE15']:.4f} -> {after['ECE15']:.4f}\n"
            f"Macro-F1: {before['Macro_F1']:.4f} -> {after['Macro_F1']:.4f}"
        )

    # Also save calibrated validation probabilities
    np.save(
        eval_dir / "validation_probs_calibrated.npy",
        softmax(val_logits / T, axis=1)
    )

# ---------- 6. Save per-seed results ----------
results = pd.DataFrame(rows)
per_seed_path = calibration_dir / "wav2vec2_new_temperature_scaling_per_seed.csv"
results.to_csv(per_seed_path, index=False)

# Mean and SD across the three seeds, separately for each dataset
metric_cols = [
    c for c in results.columns
    if c not in {"seed", "dataset"}
]
summary_rows = []

for dataset_name, group in results.groupby("dataset"):
    out = {"dataset": dataset_name, "n_seeds": len(group)}
    for col in metric_cols:
        out[f"{col}_mean"] = group[col].mean()
        out[f"{col}_sd"] = group[col].std(ddof=1)
    summary_rows.append(out)

summary = pd.DataFrame(summary_rows)
summary_path = calibration_dir / "wav2vec2_new_temperature_scaling_summary.csv"
summary.to_csv(summary_path, index=False)

print("\n\n" + "=" * 75)
print("TEMPERATURE SCALING COMPLETE")
print("=" * 75)
print("\nPer-seed results:")
display(results.round(5))

print("\nMean ± SD across seeds:")
display(summary.round(5))

print("\nSaved files:")
print(per_seed_path)
print(summary_path)
print("Calibrated probabilities saved inside each seed's evaluation folder.")
