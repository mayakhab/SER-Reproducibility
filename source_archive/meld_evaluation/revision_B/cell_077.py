
# ============================================================
# MELD CROSS-DATASET — PREDICTION DIAGNOSTIC AUDIT
# No training / no additional model inference
# ============================================================

import os
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import (
    confusion_matrix, classification_report, f1_score
)
pass  # Historical Colab mount omitted.

MOUNT = "./workspace"
if not os.path.ismount(MOUNT):
    pass  # Historical Colab mount omitted.

BASE = Path(MOUNT) / "revision"
ROOT = BASE / "third_dataset_MELD"
OUT = ROOT / "cross_dataset_evaluation"

LABELS = ["angry", "disgust", "fear", "happy", "neutral", "sad"]
PREFIXES = {
    "CNN": "cnn",
    "LSTM": "lstm",
    "CNN-LSTM": "cnnlstm",
    "Transformer": "transformer"
}
SEEDS = [42, 123, 2026]

y = np.load(ROOT / "meld_test_labels.npy")
manifest = pd.read_csv(
    ROOT / "meld_test_evaluation_index.csv"
)

assert len(y) == 2329
assert np.array_equal(
    y, manifest["label_id"].to_numpy(dtype=int)
)

print("=" * 65)
print("MELD — TRUE EMOTION DISTRIBUTION")
print("=" * 65)

truth_counts = pd.Series(
    y
).value_counts().reindex(range(6), fill_value=0)

for i, label in enumerate(LABELS):
    print(
        f"{label:9s}: {truth_counts[i]:4d} "
        f"({truth_counts[i] / len(y):.1%})"
    )

rows = []
recall_rows = []

for model, prefix in PREFIXES.items():
    for seed in SEEDS:
        pred_path = OUT / f"{prefix}_seed{seed}_meld_predictions.npy"
        logits_path = OUT / f"{prefix}_seed{seed}_meld_logits.npy"

        assert pred_path.is_file(), pred_path
        assert logits_path.is_file(), logits_path

        preds = np.load(pred_path)
        logits = np.load(logits_path)

        assert preds.shape == (2329,)
        assert logits.shape == (2329, 6)
        assert np.array_equal(preds, logits.argmax(axis=1))

        cm = confusion_matrix(y, preds, labels=range(6))
        report = classification_report(
            y, preds,
            labels=list(range(6)),
            target_names=LABELS,
            zero_division=0,
            output_dict=True
        )

        pred_counts = np.bincount(preds, minlength=6)
        most_predicted = int(pred_counts.argmax())

        row = {
            "Model": model,
            "Seed": seed,
            "Macro_F1": f1_score(
                y, preds, labels=range(6),
                average="macro", zero_division=0
            ),
            "Most_Predicted": LABELS[most_predicted],
            "Most_Predicted_Percent":
                100 * pred_counts[most_predicted] / len(preds),
        }

        for i, emotion in enumerate(LABELS):
            row[f"Pred_{emotion}"] = int(pred_counts[i])
            recall_rows.append({
                "Model": model,
                "Seed": seed,
                "Emotion": emotion,
                "Recall": report[emotion]["recall"],
                "F1": report[emotion]["f1-score"]
            })

        rows.append(row)

diagnostics = pd.DataFrame(rows)
class_diagnostics = pd.DataFrame(recall_rows)

diagnostics.to_csv(
    OUT / "meld_prediction_distribution_audit.csv",
    index=False
)
class_diagnostics.to_csv(
    OUT / "meld_class_diagnostic_audit.csv",
    index=False
)

print("\n" + "=" * 65)
print("DOMINANT PREDICTIONS — ALL 12 RUNS")
print("=" * 65)
print(
    diagnostics[
        ["Model", "Seed", "Macro_F1",
         "Most_Predicted", "Most_Predicted_Percent"]
    ].round(3).to_string(index=False)
)

print("\n" + "=" * 65)
print("PREDICTION COUNTS — SEED 42")
print("=" * 65)
columns = ["Model"] + [f"Pred_{x}" for x in LABELS]
print(
    diagnostics[diagnostics.Seed == 42][columns]
    .to_string(index=False)
)

print("\n" + "=" * 65)
print("PER-CLASS RECALL — THREE-SEED MEAN")
print("=" * 65)
recall_table = class_diagnostics.pivot_table(
    index="Model",
    columns="Emotion",
    values="Recall",
    aggfunc="mean"
)
print(recall_table.reindex(columns=LABELS).round(3).to_string())

print("\nMELD DIAGNOSTIC AUDIT COMPLETED")
