# ============================================================
# FINAL SER MASTER ANALYSIS
# 5 MODELS × 7 TRAINING SIZES
# MEAN ± SD ACROSS 3 SEEDS
# NO TRAINING
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# 1. OUTPUT FOLDER
# ============================================================

OUT_DIR = "./workspace/SER_FINAL_ANALYSIS"
os.makedirs(OUT_DIR, exist_ok=True)

print("=" * 100)
print("FINAL SER ANALYSIS")
print("=" * 100)
print("Output folder:", OUT_DIR)


# ============================================================
# 2. FINAL VERIFIED RESULTS
# ============================================================

rows = [

    # ========================================================
    # CNN
    # ========================================================

    ["CNN", 400,  0.3562, 0.0198, 0.3181, 0.0225, 0.3509, 0.0229],
    ["CNN", 800,  0.3606, 0.0135, 0.3545, 0.0153, 0.3572, 0.0137],
    ["CNN", 1200, 0.3805, 0.0223, 0.3678, 0.0174, 0.3812, 0.0241],
    ["CNN", 2000, 0.3917, 0.0318, 0.3684, 0.0300, 0.3881, 0.0339],
    ["CNN", 3000, 0.4099, 0.0255, 0.3880, 0.0297, 0.4106, 0.0318],
    ["CNN", 4000, 0.3949, 0.0279, 0.3755, 0.0278, 0.3900, 0.0239],
    ["CNN", 5402, 0.4462, 0.0491, 0.4349, 0.0473, 0.4444, 0.0509],


    # ========================================================
    # LSTM
    # ========================================================

    ["LSTM", 400,  0.3757, 0.0054, 0.3648, 0.0056, 0.3720, 0.0043],
    ["LSTM", 800,  0.3931, 0.0175, 0.3765, 0.0358, 0.3950, 0.0189],
    ["LSTM", 1200, 0.4410, 0.0155, 0.4408, 0.0180, 0.4415, 0.0167],
    ["LSTM", 2000, 0.4878, 0.0048, 0.4809, 0.0047, 0.4901, 0.0063],
    ["LSTM", 3000, 0.5022, 0.0084, 0.5001, 0.0096, 0.5032, 0.0105],
    ["LSTM", 4000, 0.5396, 0.0062, 0.5399, 0.0065, 0.5411, 0.0049],
    ["LSTM", 5402, 0.5568, 0.0205, 0.5592, 0.0192, 0.5573, 0.0190],


    # ========================================================
    # CNN-LSTM
    # ========================================================

    ["CNN-LSTM", 400,  0.4260, 0.0045, 0.4140, 0.0145, 0.4257, 0.0078],
    ["CNN-LSTM", 800,  0.4763, 0.0151, 0.4723, 0.0131, 0.4762, 0.0111],
    ["CNN-LSTM", 1200, 0.5012, 0.0105, 0.4961, 0.0152, 0.5038, 0.0119],
    ["CNN-LSTM", 2000, 0.5296, 0.0150, 0.5223, 0.0178, 0.5315, 0.0158],
    ["CNN-LSTM", 3000, 0.5570, 0.0151, 0.5528, 0.0160, 0.5554, 0.0148],
    ["CNN-LSTM", 4000, 0.5643, 0.0176, 0.5627, 0.0159, 0.5661, 0.0168],
    ["CNN-LSTM", 5402, 0.6008, 0.0045, 0.6008, 0.0047, 0.6017, 0.0040],


    # ========================================================
    # TRANSFORMER
    # ========================================================

    ["Transformer", 400,  0.3899, 0.0031, 0.3740, 0.0082, 0.3872, 0.0049],
    ["Transformer", 800,  0.3978, 0.0061, 0.3816, 0.0121, 0.3964, 0.0066],
    ["Transformer", 1200, 0.3996, 0.0115, 0.3882, 0.0190, 0.4028, 0.0140],
    ["Transformer", 2000, 0.4391, 0.0010, 0.4269, 0.0071, 0.4417, 0.0030],
    ["Transformer", 3000, 0.4649, 0.0151, 0.4602, 0.0190, 0.4662, 0.0148],
    ["Transformer", 4000, 0.4884, 0.0215, 0.4880, 0.0191, 0.4893, 0.0218],
    ["Transformer", 5402, 0.5087, 0.0167, 0.5059, 0.0163, 0.5095, 0.0181],


    # ========================================================
    # WAV2VEC2
    # ========================================================

    ["Wav2Vec2", 400,  0.5185, 0.0091, 0.5123, 0.0088, 0.5193, 0.0085],
    ["Wav2Vec2", 800,  0.6114, 0.0131, 0.6136, 0.0130, 0.6135, 0.0127],
    ["Wav2Vec2", 1200, 0.6450, 0.0134, 0.6468, 0.0123, 0.6476, 0.0136],
    ["Wav2Vec2", 2000, 0.6752, 0.0117, 0.6733, 0.0112, 0.6786, 0.0131],
    ["Wav2Vec2", 3000, 0.6870, 0.0157, 0.6875, 0.0152, 0.6874, 0.0160],
    ["Wav2Vec2", 4000, 0.7197, 0.0009, 0.7180, 0.0006, 0.7216, 0.0027],
    ["Wav2Vec2", 5402, 0.7225, 0.0065, 0.7223, 0.0059, 0.7266, 0.0075],
]


columns = [
    "model",
    "train_size",

    "accuracy_mean",
    "accuracy_sd",

    "macro_f1_mean",
    "macro_f1_sd",

    "balanced_accuracy_mean",
    "balanced_accuracy_sd"
]


df = pd.DataFrame(
    rows,
    columns=columns
)


# ============================================================
# 3. VALIDATE DATA
# ============================================================

EXPECTED_MODELS = [
    "CNN",
    "LSTM",
    "CNN-LSTM",
    "Transformer",
    "Wav2Vec2"
]

EXPECTED_SIZES = [
    400,
    800,
    1200,
    2000,
    3000,
    4000,
    5402
]

assert len(df) == 35, (
    f"Expected 35 rows, found {len(df)}"
)

assert df.isna().sum().sum() == 0, (
    "Missing values detected."
)

for model in EXPECTED_MODELS:

    part = df[
        df["model"] == model
    ]

    assert len(part) == 7

    assert (
        sorted(part["train_size"].tolist())
        == EXPECTED_SIZES
    )

print("\n✅ 35/35 mean-result rows verified")
print("✅ 5 models")
print("✅ 7 training sizes")
print("✅ Mean ± SD available for all three metrics")


# ============================================================
# 4. SAVE MASTER CSV
# ============================================================

MASTER_FILE = os.path.join(
    OUT_DIR,
    "SER_5models_7sizes_master_results.csv"
)

df.to_csv(
    MASTER_FILE,
    index=False
)

print("\n✅ Master CSV saved:")
print(MASTER_FILE)


# ============================================================
# 5. PRETTY MEAN ± SD TABLE
# ============================================================

def mean_sd(mean, sd):
    return f"{mean:.4f} ± {sd:.4f}"


pretty = df[
    [
        "model",
        "train_size"
    ]
].copy()

pretty["Accuracy"] = df.apply(
    lambda r:
        mean_sd(
            r["accuracy_mean"],
            r["accuracy_sd"]
        ),
    axis=1
)

pretty["Macro-F1"] = df.apply(
    lambda r:
        mean_sd(
            r["macro_f1_mean"],
            r["macro_f1_sd"]
        ),
    axis=1
)

pretty["Balanced Accuracy"] = df.apply(
    lambda r:
        mean_sd(
            r["balanced_accuracy_mean"],
            r["balanced_accuracy_sd"]
        ),
    axis=1
)

PRETTY_FILE = os.path.join(
    OUT_DIR,
    "SER_5models_final_mean_sd_table.csv"
)

pretty.to_csv(
    PRETTY_FILE,
    index=False
)

print("\n" + "=" * 120)
print("FINAL MEAN ± SD TABLE")
print("=" * 120)

print(
    pretty.to_string(
        index=False
    )
)


# ============================================================
# 6. MACRO-F1 WIDE TABLE
# ============================================================

macro_table = df.pivot(
    index="train_size",
    columns="model",
    values="macro_f1_mean"
)

macro_table = macro_table[
    EXPECTED_MODELS
]

MACRO_TABLE_FILE = os.path.join(
    OUT_DIR,
    "SER_macro_f1_comparison_table.csv"
)

macro_table.to_csv(
    MACRO_TABLE_FILE
)

print("\n" + "=" * 100)
print("MACRO-F1 MEAN COMPARISON")
print("=" * 100)

print(
    macro_table
    .round(4)
    .to_string()
)


# ============================================================
# 7. RANKING AT FULL TRAINING SIZE = 5402
# ============================================================

full = (
    df[
        df["train_size"] == 5402
    ]
    .copy()
    .sort_values(
        "macro_f1_mean",
        ascending=False
    )
    .reset_index(drop=True)
)

full.insert(
    0,
    "rank",
    np.arange(
        1,
        len(full) + 1
    )
)

ranking = full[
    [
        "rank",
        "model",
        "accuracy_mean",
        "accuracy_sd",
        "macro_f1_mean",
        "macro_f1_sd",
        "balanced_accuracy_mean",
        "balanced_accuracy_sd"
    ]
]

RANKING_FILE = os.path.join(
    OUT_DIR,
    "SER_ranking_at_5402.csv"
)

ranking.to_csv(
    RANKING_FILE,
    index=False
)

print("\n" + "=" * 100)
print("MODEL RANKING AT TRAIN SIZE = 5402")
print("=" * 100)

print(
    ranking
    .round(4)
    .to_string(index=False)
)


# ============================================================
# 8. IMPROVEMENT FROM 400 -> 5402
# ============================================================

improvements = []

for model in EXPECTED_MODELS:

    part = (
        df[
            df["model"] == model
        ]
        .set_index("train_size")
    )

    f1_400 = part.loc[
        400,
        "macro_f1_mean"
    ]

    f1_5402 = part.loc[
        5402,
        "macro_f1_mean"
    ]

    acc_400 = part.loc[
        400,
        "accuracy_mean"
    ]

    acc_5402 = part.loc[
        5402,
        "accuracy_mean"
    ]

    bal_400 = part.loc[
        400,
        "balanced_accuracy_mean"
    ]

    bal_5402 = part.loc[
        5402,
        "balanced_accuracy_mean"
    ]

    improvements.append(
        {
            "model": model,

            "macro_f1_400":
                f1_400,

            "macro_f1_5402":
                f1_5402,

            "macro_f1_absolute_gain":
                f1_5402 - f1_400,

            "macro_f1_gain_percentage_points":
                (f1_5402 - f1_400) * 100,

            "accuracy_gain_percentage_points":
                (acc_5402 - acc_400) * 100,

            "balanced_accuracy_gain_percentage_points":
                (bal_5402 - bal_400) * 100
        }
    )


improvement_df = (
    pd.DataFrame(
        improvements
    )
    .sort_values(
        "macro_f1_gain_percentage_points",
        ascending=False
    )
    .reset_index(drop=True)
)


IMPROVEMENT_FILE = os.path.join(
    OUT_DIR,
    "SER_scaling_gain_400_to_5402.csv"
)

improvement_df.to_csv(
    IMPROVEMENT_FILE,
    index=False
)

print("\n" + "=" * 100)
print("SCALING GAIN: 400 -> 5402")
print("=" * 100)

print(
    improvement_df[
        [
            "model",
            "macro_f1_400",
            "macro_f1_5402",
            "macro_f1_gain_percentage_points"
        ]
    ]
    .round(4)
    .to_string(index=False)
)


# ============================================================
# 9. BEST MODEL AT EACH TRAINING SIZE
# ============================================================

best_by_size = (
    df
    .sort_values(
        [
            "train_size",
            "macro_f1_mean"
        ],
        ascending=[
            True,
            False
        ]
    )
    .groupby(
        "train_size",
        as_index=False
    )
    .first()
)

best_by_size = best_by_size[
    [
        "train_size",
        "model",
        "macro_f1_mean",
        "macro_f1_sd",
        "accuracy_mean",
        "balanced_accuracy_mean"
    ]
]

BEST_FILE = os.path.join(
    OUT_DIR,
    "SER_best_model_each_training_size.csv"
)

best_by_size.to_csv(
    BEST_FILE,
    index=False
)

print("\n" + "=" * 100)
print("BEST MODEL AT EACH TRAINING SIZE")
print("=" * 100)

print(
    best_by_size
    .round(4)
    .to_string(index=False)
)


# ============================================================
# 10. FIGURE 1 — MACRO-F1 WITH ERROR BARS
# ============================================================

plt.figure(
    figsize=(9, 6)
)

for model in EXPECTED_MODELS:

    part = (
        df[
            df["model"] == model
        ]
        .sort_values(
            "train_size"
        )
    )

    plt.errorbar(
        part["train_size"],
        part["macro_f1_mean"],
        yerr=part["macro_f1_sd"],
        marker="o",
        capsize=4,
        linewidth=1.7,
        label=model
    )

plt.xlabel(
    "Training Set Size",
    fontsize=12
)

plt.ylabel(
    "Macro-F1",
    fontsize=12
)

plt.title(
    "SER Model Performance Across Training Set Sizes",
    fontsize=13
)

plt.xticks(
    EXPECTED_SIZES
)

plt.legend()

plt.grid(
    alpha=0.25
)

plt.tight_layout()

F1_FIG = os.path.join(
    OUT_DIR,
    "Figure_MacroF1_ErrorBars.png"
)

plt.savefig(
    F1_FIG,
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 11. FIGURE 2 — ACCURACY WITH ERROR BARS
# ============================================================

plt.figure(
    figsize=(9, 6)
)

for model in EXPECTED_MODELS:

    part = (
        df[
            df["model"] == model
        ]
        .sort_values(
            "train_size"
        )
    )

    plt.errorbar(
        part["train_size"],
        part["accuracy_mean"],
        yerr=part["accuracy_sd"],
        marker="o",
        capsize=4,
        linewidth=1.7,
        label=model
    )

plt.xlabel(
    "Training Set Size",
    fontsize=12
)

plt.ylabel(
    "Accuracy",
    fontsize=12
)

plt.title(
    "Accuracy Across Training Set Sizes",
    fontsize=13
)

plt.xticks(
    EXPECTED_SIZES
)

plt.legend()

plt.grid(
    alpha=0.25
)

plt.tight_layout()

ACC_FIG = os.path.join(
    OUT_DIR,
    "Figure_Accuracy_ErrorBars.png"
)

plt.savefig(
    ACC_FIG,
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 12. FIGURE 3 — BALANCED ACCURACY WITH ERROR BARS
# ============================================================

plt.figure(
    figsize=(9, 6)
)

for model in EXPECTED_MODELS:

    part = (
        df[
            df["model"] == model
        ]
        .sort_values(
            "train_size"
        )
    )

    plt.errorbar(
        part["train_size"],
        part["balanced_accuracy_mean"],
        yerr=part["balanced_accuracy_sd"],
        marker="o",
        capsize=4,
        linewidth=1.7,
        label=model
    )

plt.xlabel(
    "Training Set Size",
    fontsize=12
)

plt.ylabel(
    "Balanced Accuracy",
    fontsize=12
)

plt.title(
    "Balanced Accuracy Across Training Set Sizes",
    fontsize=13
)

plt.xticks(
    EXPECTED_SIZES
)

plt.legend()

plt.grid(
    alpha=0.25
)

plt.tight_layout()

BAL_FIG = os.path.join(
    OUT_DIR,
    "Figure_BalancedAccuracy_ErrorBars.png"
)

plt.savefig(
    BAL_FIG,
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 13. FINAL AUTOMATIC OBSERVATIONS
# ============================================================

best_full = full.iloc[0]

wav = (
    df[
        df["model"] == "Wav2Vec2"
    ]
    .set_index("train_size")
)

wav_gain_400_5402 = (
    wav.loc[
        5402,
        "macro_f1_mean"
    ]
    -
    wav.loc[
        400,
        "macro_f1_mean"
    ]
)

wav_gain_4000_5402 = (
    wav.loc[
        5402,
        "macro_f1_mean"
    ]
    -
    wav.loc[
        4000,
        "macro_f1_mean"
    ]
)


print("\n" + "=" * 100)
print("AUTOMATIC KEY RESULTS")
print("=" * 100)

print(
    "\nBest full-data model:",
    best_full["model"]
)

print(
    "Full-data Macro-F1:",
    f"{best_full['macro_f1_mean']:.4f}",
    "±",
    f"{best_full['macro_f1_sd']:.4f}"
)

print(
    "Full-data Accuracy:",
    f"{best_full['accuracy_mean']:.4f}",
    "±",
    f"{best_full['accuracy_sd']:.4f}"
)

print(
    "Full-data Balanced Accuracy:",
    f"{best_full['balanced_accuracy_mean']:.4f}",
    "±",
    f"{best_full['balanced_accuracy_sd']:.4f}"
)

print(
    "\nWav2Vec2 Macro-F1 gain "
    "400 -> 5402:",
    f"{wav_gain_400_5402:.4f}",
    f"({wav_gain_400_5402 * 100:.2f} percentage points)"
)

print(
    "Wav2Vec2 Macro-F1 gain "
    "4000 -> 5402:",
    f"{wav_gain_4000_5402:.4f}",
    f"({wav_gain_4000_5402 * 100:.2f} percentage points)"
)


# ============================================================
# 14. LIST SAVED FILES
# ============================================================

print("\n" + "=" * 100)
print("✅ FINAL ANALYSIS COMPLETE")
print("=" * 100)

print("\nSaved files:")

for filename in sorted(
    os.listdir(
        OUT_DIR
    )
):

    print(
        "•",
        os.path.join(
            OUT_DIR,
            filename
        )
    )