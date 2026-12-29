
# ============================================================
# SER REVISION — WAV2VEC2 THREE-SEED FINAL EVALUATION
# Original Test: 1690 samples
# MELD External Test: 2329 samples
# No training — no checkpoint modifications
# ============================================================

import os
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report
)
from transformers import Wav2Vec2ForSequenceClassification
# Historical Colab import omitted.

MOUNT = "./workspace"
if not os.path.ismount(MOUNT):
    pass  # Historical Drive mount omitted.

BASE = Path("./workspace/revision")
ROOT = BASE / "wav2vec2_new_retraining"
MELD = BASE / "third_dataset_MELD"

SEEDS = [42, 123, 2026]
BATCH_SIZE = 2
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

EMOTIONS = [
    "angry", "disgust", "fear",
    "happy", "neutral", "sad"
]

EXPECTED_LABELS = {
    i: name for i, name in enumerate(EMOTIONS)
}

print("=" * 70)
print("WAV2VEC2 — THREE-SEED FINAL TEST EVALUATION")
print("=" * 70)
print("Device:", DEVICE)

# ------------------------------------------------------------
# DATA
# ------------------------------------------------------------

waves = np.load(
    BASE / "preprocessed/ser_waveforms_64000.npy",
    mmap_mode="r"
)

original_test = pd.read_csv(
    BASE / "training_indices/test_indices.csv"
)

meld_test = pd.read_csv(
    MELD / "meld_test_evaluation_index.csv"
)

assert waves.shape == (8498, 64000)
assert len(original_test) == 1690
assert len(meld_test) == 2329

assert meld_test["wav_path"].map(
    lambda p: Path(p).is_file()
).all()

assert np.array_equal(
    np.load(MELD / "meld_test_labels.npy"),
    meld_test["label_id"].to_numpy(dtype=np.int64)
)

def normalize_wave(audio):
    audio = np.asarray(audio, dtype=np.float32)

    if len(audio) >= 64000:
        audio = audio[:64000]
    else:
        audio = np.pad(
            audio, (0, 64000 - len(audio))
        )

    assert np.isfinite(audio).all()

    return (
        (audio - audio.mean()) /
        (audio.std() + 1e-7)
    ).astype(np.float32)


class OriginalTestDataset(Dataset):
    def __len__(self):
        return len(original_test)

    def __getitem__(self, i):
        row = original_test.iloc[i]
        audio = np.array(
            waves[int(row["cache_index"])],
            dtype=np.float32,
            copy=True
        )
        return (
            torch.from_numpy(normalize_wave(audio)),
            int(row["label_id"])
        )


class MELDTestDataset(Dataset):
    def __len__(self):
        return len(meld_test)

    def __getitem__(self, i):
        row = meld_test.iloc[i]

        audio, sr = sf.read(
            row["wav_path"],
            dtype="float32"
        )

        assert sr == 16000

        if audio.ndim == 2:
            audio = audio.mean(axis=1)

        return (
            torch.from_numpy(normalize_wave(audio)),
            int(row["label_id"])
        )


DATASETS = {
    "Original_Test": OriginalTestDataset(),
    "MELD_Test": MELDTestDataset()
}

# ------------------------------------------------------------
# EVALUATION
# ------------------------------------------------------------

@torch.inference_mode()
def evaluate_model(model, dataset, seed, dataset_name, out):

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE == "cuda")
    )

    all_logits = []
    all_labels = []

    for batch_index, (audio, labels) in enumerate(loader):

        audio = audio.to(DEVICE)

        if DEVICE == "cuda":
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(input_values=audio).logits
        else:
            logits = model(input_values=audio).logits

        all_logits.append(
            logits.float().cpu().numpy()
        )
        all_labels.append(labels.numpy())

        if (batch_index + 1) % 300 == 0:
            print(
                f"Seed {seed} | {dataset_name}: "
                f"{min((batch_index+1)*BATCH_SIZE, len(dataset))}"
                f"/{len(dataset)}",
                flush=True
            )

    logits = np.concatenate(all_logits)
    labels = np.concatenate(all_labels)
    predictions = logits.argmax(axis=1)

    assert logits.shape == (len(dataset), 6)
    assert np.isfinite(logits).all()

    prefix = dataset_name.lower()

    np.save(out / f"{prefix}_logits.npy", logits)
    np.save(out / f"{prefix}_labels.npy", labels)
    np.save(out / f"{prefix}_predictions.npy", predictions)

    matrix = confusion_matrix(
        labels,
        predictions,
        labels=list(range(6))
    )

    pd.DataFrame(
        matrix,
        index=EMOTIONS,
        columns=EMOTIONS
    ).to_csv(
        out / f"{prefix}_confusion.csv"
    )

    report = classification_report(
        labels,
        predictions,
        labels=list(range(6)),
        target_names=EMOTIONS,
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report).T.to_csv(
        out / f"{prefix}_classification_report.csv"
    )

    return {
        "Model": "Wav2Vec2",
        "Seed": seed,
        "Dataset": dataset_name,
        "N_Samples": int(len(labels)),
        "Accuracy": float(
            accuracy_score(labels, predictions)
        ),
        "Macro_F1": float(
            f1_score(
                labels,
                predictions,
                labels=list(range(6)),
                average="macro",
                zero_division=0
            )
        ),
        "Balanced_Accuracy": float(
            balanced_accuracy_score(labels, predictions)
        ),
        "Weighted_F1": float(
            f1_score(
                labels,
                predictions,
                average="weighted",
                zero_division=0
            )
        )
    }


# ------------------------------------------------------------
# RUN ALL THREE SEEDS
# ------------------------------------------------------------

all_results = []

for seed in SEEDS:

    run = ROOT / f"seed{seed}"
    checkpoint = run / "best_model"
    out = run / "evaluation"
    out.mkdir(parents=True, exist_ok=True)

    assert (checkpoint / "config.json").is_file()
    assert list(checkpoint.glob("*.safetensors"))

    # Seed 42 was evaluated earlier.
    # Reuse only when all saved prediction files are valid.
    existing_results = {}

    for name, dataset in DATASETS.items():
        prefix = name.lower()

        logit_file = out / f"{prefix}_logits.npy"
        label_file = out / f"{prefix}_labels.npy"
        prediction_file = out / f"{prefix}_predictions.npy"

        if all(p.is_file() for p in [
            logit_file, label_file, prediction_file
        ]):
            logits = np.load(logit_file)
            labels = np.load(label_file)
            predictions = np.load(prediction_file)

            expected = (
                original_test["label_id"].to_numpy(dtype=int)
                if name == "Original_Test"
                else meld_test["label_id"].to_numpy(dtype=int)
            )

            if (
                logits.shape == (len(dataset), 6)
                and labels.shape == (len(dataset),)
                and predictions.shape == (len(dataset),)
                and np.array_equal(labels, expected)
                and np.array_equal(predictions, logits.argmax(axis=1))
                and np.isfinite(logits).all()
            ):
                existing_results[name] = {
                    "Model": "Wav2Vec2",
                    "Seed": seed,
                    "Dataset": name,
                    "N_Samples": len(labels),
                    "Accuracy": float(
                        accuracy_score(labels, predictions)
                    ),
                    "Macro_F1": float(
                        f1_score(
                            labels,
                            predictions,
                            average="macro",
                            labels=list(range(6)),
                            zero_division=0
                        )
                    ),
                    "Balanced_Accuracy": float(
                        balanced_accuracy_score(labels, predictions)
                    ),
                    "Weighted_F1": float(
                        f1_score(
                            labels,
                            predictions,
                            average="weighted",
                            zero_division=0
                        )
                    )
                }

    missing = [
        name for name in DATASETS
        if name not in existing_results
    ]

    model = None

    if missing:
        print(f"\nLoading Wav2Vec2 seed {seed}...")

        gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

        model = Wav2Vec2ForSequenceClassification.from_pretrained(
            str(checkpoint),
            local_files_only=True
        )

        actual_labels = {
            int(k): str(v)
            for k, v in model.config.id2label.items()
        }

        assert actual_labels == EXPECTED_LABELS, (
            f"Label mapping mismatch for seed {seed}"
        )

        model.to(DEVICE)
        model.eval()

    for name, dataset in DATASETS.items():

        if name in existing_results:
            result = existing_results[name]
            print(f"Seed {seed} | {name}: verified saved predictions")

        else:
            print(f"Seed {seed} | Evaluating {name}...")
            result = evaluate_model(
                model, dataset, seed, name, out
            )

        all_results.append(result)

        print(
            f"Seed {seed} | {name} | "
            f"Accuracy={result['Accuracy']:.4f} | "
            f"Macro-F1={result['Macro_F1']:.4f} | "
            f"Balanced Acc={result['Balanced_Accuracy']:.4f}",
            flush=True
        )

    if model is not None:
        del model

    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()


# ------------------------------------------------------------
# SAVE PER-SEED AND AGGREGATED RESULTS
# ------------------------------------------------------------

per_seed = pd.DataFrame(all_results).sort_values(
    ["Dataset", "Seed"]
)

per_seed.to_csv(
    ROOT / "wav2vec2_three_seed_test_results.csv",
    index=False
)

summary_rows = []

for name in ["Original_Test", "MELD_Test"]:

    subset = per_seed[per_seed["Dataset"] == name]

    assert len(subset) == 3

    row = {
        "Dataset": name,
        "N_Seeds": 3,
        "N_Samples": int(subset["N_Samples"].iloc[0])
    }

    for metric in [
        "Accuracy",
        "Macro_F1",
        "Balanced_Accuracy",
        "Weighted_F1"
    ]:
        row[f"{metric}_Mean"] = subset[metric].mean()
        row[f"{metric}_SD"] = subset[metric].std(ddof=1)

    summary_rows.append(row)

summary = pd.DataFrame(summary_rows)

summary.to_csv(
    ROOT / "wav2vec2_three_seed_test_summary.csv",
    index=False
)

print("\n" + "=" * 75)
print("WAV2VEC2 — ALL THREE SEEDS: PER-SEED RESULTS")
print("=" * 75)
print(
    per_seed[
        ["Seed", "Dataset", "Accuracy",
         "Macro_F1", "Balanced_Accuracy"]
    ].round(4).to_string(index=False)
)

print("\n" + "=" * 75)
print("WAV2VEC2 — THREE-SEED FINAL SUMMARY")
print("=" * 75)

for _, row in summary.iterrows():
    print(
        f"{row['Dataset']:15s} | "
        f"Macro-F1: {row['Macro_F1_Mean']:.4f} "
        f"± {row['Macro_F1_SD']:.4f} | "
        f"Accuracy: {row['Accuracy_Mean']:.4f} "
        f"± {row['Accuracy_SD']:.4f} | "
        f"Balanced Acc: {row['Balanced_Accuracy_Mean']:.4f}"
    )

print("\nWAV2VEC2 THREE-SEED EVALUATION COMPLETED")
