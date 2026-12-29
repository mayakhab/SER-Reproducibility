# ============================================================
# WAV2VEC2 FULL-DATA (5402)
# CONFUSION MATRIX + PER-CLASS RECALL
# MEAN ± SD ACROSS 3 SEEDS
# NO TRAINING
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    precision_recall_fscore_support
)

# ============================================================
# 1. CONFIG
# ============================================================

SEEDS = [42, 123, 2026]
TRAIN_SIZE = 5402

# This is the class order used in the clean experiments.
CLASS_NAMES = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad"
]

N_CLASSES = len(CLASS_NAMES)

OUT_DIR = "./workspace/SER_FINAL_ANALYSIS"
os.makedirs(OUT_DIR, exist_ok=True)


# ============================================================
# 2. LOCATE SAVED WAV2VEC2 FILES
# ============================================================

candidate_dirs = [
    "./workspace/wav2vec2_final_results",
    "./workspace/SER_Wav2Vec2_Continuation"
]

RESULT_DIR = None

for d in candidate_dirs:

    required = []

    for seed in SEEDS:

        required.extend([
            os.path.join(
                d,
                f"size{TRAIN_SIZE}_seed{seed}_test_true.npy"
            ),

            os.path.join(
                d,
                f"size{TRAIN_SIZE}_seed{seed}_test_pred.npy"
            ),

            os.path.join(
                d,
                f"size{TRAIN_SIZE}_seed{seed}_test_prob.npy"
            )
        ])

    if all(os.path.exists(x) for x in required):

        RESULT_DIR = d
        break


if RESULT_DIR is None:

    raise FileNotFoundError(
        "❌ Could not find complete 5402 prediction files."
    )


print("=" * 90)
print("WAV2VEC2 5402 — PER-CLASS ANALYSIS")
print("=" * 90)

print("\nUsing:")
print(RESULT_DIR)


# ============================================================
# 3. LOAD ALL SEEDS
# ============================================================

all_true = []
all_pred = []
all_prob = []

for seed in SEEDS:

    y_true = np.load(
        os.path.join(
            RESULT_DIR,
            f"size{TRAIN_SIZE}_seed{seed}_test_true.npy"
        )
    )

    y_pred = np.load(
        os.path.join(
            RESULT_DIR,
            f"size{TRAIN_SIZE}_seed{seed}_test_pred.npy"
        )
    )

    probs = np.load(
        os.path.join(
            RESULT_DIR,
            f"size{TRAIN_SIZE}_seed{seed}_test_prob.npy"
        )
    )

    all_true.append(y_true)
    all_pred.append(y_pred)
    all_prob.append(probs)

    print(
        f"\nSeed {seed}:"
        f" true={y_true.shape}"
        f" pred={y_pred.shape}"
        f" prob={probs.shape}"
    )


# ============================================================
# 4. SANITY CHECKS
# ============================================================

print("\n" + "=" * 90)
print("SANITY CHECK")
print("=" * 90)

# All seeds must use exactly same fixed test set
for i in range(1, len(SEEDS)):

    assert np.array_equal(
        all_true[0],
        all_true[i]
    ), (
        f"❌ y_true differs between "
        f"seed {SEEDS[0]} and {SEEDS[i]}"
    )

print("✅ Same y_true across all three seeds")

y_true_ref = all_true[0]

print(
    "Test samples:",
    len(y_true_ref)
)

print(
    "Unique labels:",
    np.unique(y_true_ref)
)

print("\nTest class counts:")

unique, counts = np.unique(
    y_true_ref,
    return_counts=True
)

for label, count in zip(
    unique,
    counts
):

    name = (
        CLASS_NAMES[int(label)]
        if int(label) < len(CLASS_NAMES)
        else str(label)
    )

    print(
        f"{label} ({name}): {count}"
    )


# ============================================================
# 5. VERIFY METRICS FROM SAVED PREDICTIONS
# ============================================================

print("\n" + "=" * 90)
print("RECOMPUTED TEST METRICS")
print("=" * 90)

metric_rows = []

for seed, y_true, y_pred in zip(
    SEEDS,
    all_true,
    all_pred
):

    acc = accuracy_score(
        y_true,
        y_pred
    )

    f1 = f1_score(
        y_true,
        y_pred,
        average="macro"
    )

    bal = balanced_accuracy_score(
        y_true,
        y_pred
    )

    metric_rows.append({
        "seed": seed,
        "accuracy": acc,
        "macro_f1": f1,
        "balanced_accuracy": bal
    })

    print(
        f"Seed {seed}: "
        f"Acc={acc:.4f} | "
        f"Macro-F1={f1:.4f} | "
        f"BalAcc={bal:.4f}"
    )


metric_df = pd.DataFrame(
    metric_rows
)

print("\nMean ± SD:")

for metric in [
    "accuracy",
    "macro_f1",
    "balanced_accuracy"
]:

    print(
        f"{metric}: "
        f"{metric_df[metric].mean():.4f} ± "
        f"{metric_df[metric].std(ddof=1):.4f}"
    )


# ============================================================
# 6. CONFUSION MATRIX FOR EACH SEED
# ============================================================

cms_raw = []
cms_norm = []

labels = np.arange(
    N_CLASSES
)

for y_true, y_pred in zip(
    all_true,
    all_pred
):

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=labels
    )

    cms_raw.append(cm)

    cm_norm = (
        cm.astype(float)
        /
        cm.sum(
            axis=1,
            keepdims=True
        )
    )

    cms_norm.append(
        cm_norm
    )


cms_raw = np.stack(
    cms_raw
)

cms_norm = np.stack(
    cms_norm
)


# ============================================================
# 7. MEAN NORMALIZED CONFUSION MATRIX
# ============================================================

mean_cm = cms_norm.mean(
    axis=0
)

sd_cm = cms_norm.std(
    axis=0,
    ddof=1
)

print("\n" + "=" * 90)
print("MEAN NORMALIZED CONFUSION MATRIX")
print("=" * 90)

mean_cm_df = pd.DataFrame(
    mean_cm,
    index=CLASS_NAMES,
    columns=CLASS_NAMES
)

print(
    mean_cm_df
    .round(4)
    .to_string()
)


# ============================================================
# 8. PER-CLASS PRECISION / RECALL / F1
# ============================================================

class_rows = []

for seed, y_true, y_pred in zip(
    SEEDS,
    all_true,
    all_pred
):

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=labels,
            zero_division=0
        )
    )

    for i, emotion in enumerate(
        CLASS_NAMES
    ):

        class_rows.append({
            "seed": seed,
            "class_id": i,
            "emotion": emotion,
            "precision": precision[i],
            "recall": recall[i],
            "f1": f1[i],
            "support": support[i]
        })


class_df = pd.DataFrame(
    class_rows
)


# ============================================================
# 9. PER-CLASS MEAN ± SD
# ============================================================

class_summary = (
    class_df
    .groupby(
        [
            "class_id",
            "emotion"
        ]
    )
    .agg(
        precision_mean=(
            "precision",
            "mean"
        ),

        precision_sd=(
            "precision",
            "std"
        ),

        recall_mean=(
            "recall",
            "mean"
        ),

        recall_sd=(
            "recall",
            "std"
        ),

        f1_mean=(
            "f1",
            "mean"
        ),

        f1_sd=(
            "f1",
            "std"
        ),

        support=(
            "support",
            "first"
        )
    )
    .reset_index()
)


print("\n" + "=" * 110)
print("PER-CLASS PERFORMANCE — MEAN ± SD ACROSS 3 SEEDS")
print("=" * 110)

for _, r in class_summary.iterrows():

    print(
        f"{r['emotion']:8s} | "
        f"Recall "
        f"{r['recall_mean']:.4f} ± "
        f"{r['recall_sd']:.4f} | "
        f"F1 "
        f"{r['f1_mean']:.4f} ± "
        f"{r['f1_sd']:.4f} | "
        f"Precision "
        f"{r['precision_mean']:.4f} ± "
        f"{r['precision_sd']:.4f} | "
        f"Support {int(r['support'])}"
    )


# ============================================================
# 10. IDENTIFY EASIEST / HARDEST EMOTIONS
# ============================================================

best_class = (
    class_summary
    .sort_values(
        "recall_mean",
        ascending=False
    )
    .iloc[0]
)

worst_class = (
    class_summary
    .sort_values(
        "recall_mean"
    )
    .iloc[0]
)


print("\n" + "=" * 90)
print("CLASS-LEVEL SUMMARY")
print("=" * 90)

print(
    "Highest mean recall:",
    best_class["emotion"],
    f"{best_class['recall_mean']:.4f} ± "
    f"{best_class['recall_sd']:.4f}"
)

print(
    "Lowest mean recall:",
    worst_class["emotion"],
    f"{worst_class['recall_mean']:.4f} ± "
    f"{worst_class['recall_sd']:.4f}"
)


# ============================================================
# 11. PLOT MEAN NORMALIZED CONFUSION MATRIX
# ============================================================

fig, ax = plt.subplots(
    figsize=(8, 7)
)

im = ax.imshow(
    mean_cm,
    vmin=0,
    vmax=1
)

ax.set_xticks(
    np.arange(N_CLASSES)
)

ax.set_yticks(
    np.arange(N_CLASSES)
)

ax.set_xticklabels(
    CLASS_NAMES,
    rotation=45,
    ha="right"
)

ax.set_yticklabels(
    CLASS_NAMES
)

ax.set_xlabel(
    "Predicted Emotion"
)

ax.set_ylabel(
    "True Emotion"
)

ax.set_title(
    "Wav2Vec2 Mean Normalized Confusion Matrix\n"
    "Full Training Set (5402), Mean Across 3 Seeds"
)


# Add values inside cells
for i in range(N_CLASSES):

    for j in range(N_CLASSES):

        value = mean_cm[i, j]

        ax.text(
            j,
            i,
            f"{value:.2f}",
            ha="center",
            va="center"
        )


fig.colorbar(
    im,
    ax=ax,
    label="Proportion"
)

plt.tight_layout()


CM_FILE = os.path.join(
    OUT_DIR,
    "Figure_Wav2Vec2_5402_Mean_Normalized_Confusion_Matrix.png"
)

plt.savefig(
    CM_FILE,
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 12. PER-CLASS RECALL ERROR-BAR FIGURE
# ============================================================

plt.figure(
    figsize=(8, 5)
)

x = np.arange(
    len(CLASS_NAMES)
)

plt.errorbar(
    x,
    class_summary["recall_mean"],
    yerr=class_summary["recall_sd"],
    fmt="o",
    capsize=5,
    markersize=7
)

plt.xticks(
    x,
    CLASS_NAMES,
    rotation=30
)

plt.ylim(
    0,
    1
)

plt.xlabel(
    "Emotion"
)

plt.ylabel(
    "Recall"
)

plt.title(
    "Wav2Vec2 Per-Class Recall at Training Size 5402\n"
    "Mean ± SD Across 3 Seeds"
)

plt.grid(
    axis="y",
    alpha=0.25
)

plt.tight_layout()


RECALL_FIG = os.path.join(
    OUT_DIR,
    "Figure_Wav2Vec2_5402_PerClass_Recall.png"
)

plt.savefig(
    RECALL_FIG,
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 13. SAVE TABLES
# ============================================================

metric_df.to_csv(
    os.path.join(
        OUT_DIR,
        "Wav2Vec2_5402_recomputed_metrics.csv"
    ),
    index=False
)

class_df.to_csv(
    os.path.join(
        OUT_DIR,
        "Wav2Vec2_5402_per_class_all_seeds.csv"
    ),
    index=False
)

class_summary.to_csv(
    os.path.join(
        OUT_DIR,
        "Wav2Vec2_5402_per_class_mean_sd.csv"
    ),
    index=False
)

mean_cm_df.to_csv(
    os.path.join(
        OUT_DIR,
        "Wav2Vec2_5402_mean_normalized_confusion_matrix.csv"
    )
)


# Save mean + SD matrices separately

pd.DataFrame(
    sd_cm,
    index=CLASS_NAMES,
    columns=CLASS_NAMES
).to_csv(
    os.path.join(
        OUT_DIR,
        "Wav2Vec2_5402_sd_normalized_confusion_matrix.csv"
    )
)


# ============================================================
# 14. FINAL
# ============================================================

print("\n" + "=" * 100)
print("✅ WAV2VEC2 CLASS-LEVEL ANALYSIS COMPLETE")
print("=" * 100)

print("\nSaved:")

for f in sorted(
    os.listdir(OUT_DIR)
):

    if (
        "Wav2Vec2_5402" in f
        or "Wav2Vec2_5402" in f
    ):

        print(
            "•",
            os.path.join(
                OUT_DIR,
                f
            )
        )