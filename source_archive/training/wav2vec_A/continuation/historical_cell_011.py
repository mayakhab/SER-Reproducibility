# ============================================================
# SHOW ONLY THE 9 NEW WAV2VEC2 RUNS IN A SEPARATE TABLE
# ============================================================

import os
import pandas as pd

RESULTS_FILE = "./workspace/wav2vec2_remaining_9_runs.csv"

if not os.path.exists(RESULTS_FILE):
    raise FileNotFoundError(
        "❌ wav2vec2_remaining_9_runs.csv not found."
    )

df = pd.read_csv(RESULTS_FILE)

# Keep only the expected 9 runs
df = df[
    df["train_size"].isin([3000, 4000, 5402])
].copy()

df = df[
    df["seed"].isin([42, 123, 2026])
].copy()

df = (
    df
    .sort_values(["train_size", "seed"])
    .reset_index(drop=True)
)

print("=" * 90)
print("WAV2VEC2 — REMAINING 9 RUNS")
print("=" * 90)

display_cols = [
    "train_size",
    "seed",
    "accuracy",
    "macro_f1",
    "balanced_accuracy",
    "macro_precision",
    "macro_recall",
    "best_epoch",
    "best_val_macro_f1",
    "training_time_sec"
]

print(
    df[display_cols]
    .round(4)
    .to_string(index=False)
)

print("\nCompleted runs:", len(df), "/9")

# ============================================================
# SAVE 9-RUN TABLE
# ============================================================

out_file = "./workspace/wav2vec2_9_runs_table.csv"

df[display_cols].to_csv(
    out_file,
    index=False
)

print("\n✅ Saved:")
print(out_file)


# ============================================================
# MEAN ± SD FOR 3000 / 4000 / 5402
# ============================================================

summary = (
    df
    .groupby("train_size")
    .agg(
        runs=("seed", "count"),

        accuracy_mean=("accuracy", "mean"),
        accuracy_sd=("accuracy", "std"),

        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_sd=("macro_f1", "std"),

        balanced_accuracy_mean=("balanced_accuracy", "mean"),
        balanced_accuracy_sd=("balanced_accuracy", "std"),

        macro_precision_mean=("macro_precision", "mean"),
        macro_precision_sd=("macro_precision", "std"),

        macro_recall_mean=("macro_recall", "mean"),
        macro_recall_sd=("macro_recall", "std"),

        best_epoch_mean=("best_epoch", "mean"),
        training_time_mean_sec=("training_time_sec", "mean"),
    )
    .reset_index()
)

print("\n" + "=" * 90)
print("MEAN ± SD — NEW WAV2VEC2 RUNS")
print("=" * 90)

for _, row in summary.iterrows():

    print(f"\nTrain size = {int(row['train_size'])}")

    print(
        f"Accuracy: "
        f"{row['accuracy_mean']:.4f} ± "
        f"{row['accuracy_sd']:.4f}"
    )

    print(
        f"Macro-F1: "
        f"{row['macro_f1_mean']:.4f} ± "
        f"{row['macro_f1_sd']:.4f}"
    )

    print(
        f"Balanced Accuracy: "
        f"{row['balanced_accuracy_mean']:.4f} ± "
        f"{row['balanced_accuracy_sd']:.4f}"
    )

    print(
        f"Macro Precision: "
        f"{row['macro_precision_mean']:.4f} ± "
        f"{row['macro_precision_sd']:.4f}"
    )

    print(
        f"Macro Recall: "
        f"{row['macro_recall_mean']:.4f} ± "
        f"{row['macro_recall_sd']:.4f}"
    )


summary_file = (
    "./workspace/"
    "wav2vec2_9_runs_mean_sd.csv"
)

summary.to_csv(
    summary_file,
    index=False
)

print("\n✅ Mean ± SD saved:")
print(summary_file)