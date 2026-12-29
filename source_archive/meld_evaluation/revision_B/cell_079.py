
# ====================================================
# MELD — DURATION STRATIFIED EXTERNAL EVALUATION
# Existing predictions only — no training
# ====================================================

import os
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score, recall_score
pass  # Historical Colab mount omitted.

MOUNT = "./workspace"
if not os.path.ismount(MOUNT):
    pass  # Historical Colab mount omitted.

BASE = Path(MOUNT) / "revision"
ROOT = BASE / "third_dataset_MELD"
OUT = ROOT / "cross_dataset_evaluation"

quality = pd.read_csv(OUT / "meld_audio_quality_audit.csv")
manifest = pd.read_csv(ROOT / "meld_test_evaluation_index.csv")
labels = np.load(ROOT / "meld_test_labels.npy")

assert len(quality) == len(manifest) == len(labels) == 2329
assert quality["clip_name"].tolist() == manifest["clip_name"].tolist()

durations = quality["duration_sec"].to_numpy()

# Fixed duration groups, defined before inspecting the results.
groups = {
    "Under 1s": durations < 1,
    "1 to under 2s": (durations >= 1) & (durations < 2),
    "2 to under 3s": (durations >= 2) & (durations < 3),
    "3s or longer": durations >= 3
}

models = {
    "CNN": "cnn",
    "LSTM": "lstm",
    "CNN-LSTM": "cnnlstm",
    "Transformer": "transformer"
}

records = []

for model, prefix in models.items():
    for seed in [42, 123, 2026]:

        predictions = np.load(
            OUT / f"{prefix}_seed{seed}_meld_predictions.npy"
        )

        assert predictions.shape == labels.shape

        for group_name, mask in groups.items():

            yt = labels[mask]
            yp = predictions[mask]

            neutral_mask = yt == 4

            records.append({
                "Model": model,
                "Seed": seed,
                "Duration_Group": group_name,
                "Samples": int(mask.sum()),
                "Neutral_Samples": int(neutral_mask.sum()),
                "Accuracy": accuracy_score(yt, yp),
                "Macro_F1": f1_score(
                    yt, yp,
                    labels=list(range(6)),
                    average="macro",
                    zero_division=0
                ),
                "Neutral_Recall": (
                    float((yp[neutral_mask] == 4).mean())
                    if neutral_mask.any()
                    else np.nan
                )
            })

results = pd.DataFrame(records)

results.to_csv(
    OUT / "meld_duration_stratified_per_seed.csv",
    index=False
)

summary = results.groupby(
    ["Model", "Duration_Group"],
    as_index=False,
    sort=False
).agg(
    Samples=("Samples", "first"),
    Macro_F1_Mean=("Macro_F1", "mean"),
    Macro_F1_SD=("Macro_F1", "std"),
    Accuracy_Mean=("Accuracy", "mean"),
    Neutral_Recall_Mean=("Neutral_Recall", "mean")
)

summary.to_csv(
    OUT / "meld_duration_stratified_summary.csv",
    index=False
)

print("=" * 70)
print("MELD DURATION ANALYSIS — THREE-SEED SUMMARY")
print("=" * 70)

print(summary.round(4).to_string(index=False))

print("\nDURATION ANALYSIS COMPLETED")
print("Saved:", OUT)
